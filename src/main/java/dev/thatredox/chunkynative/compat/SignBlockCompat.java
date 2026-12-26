package dev.thatredox.chunkynative.compat;

import se.llbit.chunky.block.Block;
import se.llbit.chunky.block.BlockProvider;
import se.llbit.chunky.block.BlockSpec;
import se.llbit.chunky.block.minecraft.HangingSign;
import se.llbit.chunky.block.minecraft.Sign;
import se.llbit.chunky.block.minecraft.WallHangingSign;
import se.llbit.chunky.block.minecraft.WallSign;
import se.llbit.chunky.entity.Entity;
import se.llbit.chunky.main.Chunky;
import se.llbit.log.Log;
import se.llbit.math.Vector3;
import se.llbit.nbt.CompoundTag;
import se.llbit.nbt.ListTag;
import se.llbit.nbt.StringTag;
import se.llbit.nbt.Tag;

import java.lang.reflect.Field;
import java.util.Collection;
import java.util.LinkedHashSet;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Compatibility fix for an upstream Chunky bug that crashes scene loading in modded worlds.
 *
 * <p>Upstream {@code SignEntity.getFrontTextLines} / {@code getBackTextLines} (1.20+ format)
 * unconditionally read {@code front_text.messages[0..3]} / {@code back_text.messages[0..3]}.
 * Modded worlds can contain sign-like block entities whose {@code messages} list is shorter
 * than four entries; the resulting {@link IndexOutOfBoundsException} escapes
 * {@code Scene.loadChunks} and kills the scene manager thread ("Scene manager has crashed
 * due to an uncaught exception").
 *
 * <p>Upstream code is not modified. Instead this registers a {@link BlockProvider} at the
 * front of the block provider chain (via the official {@code Chunky.registerBlockProvider}
 * plugin API). It lets every other provider resolve blocks exactly as before, then rewraps
 * the four sign-family blocks ({@link Sign}, {@link WallSign}, {@link HangingSign},
 * {@link WallHangingSign}) in subclasses that pad short {@code messages} lists up to the
 * expected four entries before delegating to the upstream {@code createBlockEntity}.
 *
 * <p>Non-sign blocks pass through untouched, and any failure inside the conversion returns
 * the original block, so this can never make scene loading worse than stock Chunky.
 */
public final class SignBlockCompat {

  private static final String[] TEXT_KEYS = {"front_text", "back_text"};

  private SignBlockCompat() {}

  /**
   * Installs the sign block compatibility provider. Called from {@code ChunkyCl.attach}.
   * Never throws: worst case the fix is inactive and upstream behaviour is preserved.
   */
  public static void install(Chunky chunky) {
    try {
      chunky.registerBlockProvider(new SignFixProvider());
      Log.info("ChunkyCL: installed sign block compatibility provider (modded sign crash fix)");
    } catch (Throwable t) {
      Log.error("ChunkyCL: failed to install sign block compatibility provider", t);
    }
  }

  /**
   * Pads {@code front_text} / {@code back_text} {@code messages} lists up to four entries.
   * Missing entries become empty strings, which upstream renders as empty text lines.
   * Idempotent; missing or non-list values are left alone; never throws.
   */
  static CompoundTag padSignMessages(CompoundTag entityTag) {
    try {
      for (String key : TEXT_KEYS) {
        Tag text = entityTag.get(key);
        if (text.isError()) {
          continue;
        }
        Tag messages = text.get("messages");
        if (messages instanceof ListTag list && list.size() < 4) {
          while (list.size() < 4) {
            list.add(new StringTag(""));
          }
        }
      }
    } catch (Throwable ignored) {
      // Best-effort: on any problem the tag is passed through unchanged.
    }
    return entityTag;
  }

  /**
   * A {@link BlockProvider} that delegates to the rest of the provider chain and converts
   * sign-family blocks into padding-safe subclasses. Registered at position 0 of
   * {@link BlockSpec#blockProviders} by {@code Chunky.registerBlockProvider}.
   */
  public static class SignFixProvider implements BlockProvider {

    @Override
    public Block getBlockByTag(String namespacedName, Tag tag) {
      for (BlockProvider provider : BlockSpec.blockProviders) {
        if (provider == this) {
          continue;
        }
        Block block = provider.getBlockByTag(namespacedName, tag);
        if (block != null) {
          return convert(namespacedName, tag, block);
        }
      }
      return null;
    }

    @Override
    public Collection<String> getSupportedBlocks() {
      Set<String> names = new LinkedHashSet<>();
      for (BlockProvider provider : BlockSpec.blockProviders) {
        if (provider != this) {
          names.addAll(provider.getSupportedBlocks());
        }
      }
      return names;
    }
  }

  /**
   * Rebuilds {@code block} as a Safe* subclass when it is one of the four sign-family
   * blocks. Constructor arguments are re-extracted from the block state tag using the same
   * public helpers the upstream factories use, plus the private {@code material} field of
   * the original instance. Anything unexpected returns the original block unchanged.
   */
  static Block convert(String namespacedName, Tag tag, Block block) {
    // Every block of every loaded chunk palette comes through here. Only signs have a
    // material field, so leave the rest alone before trying to read it: a failed read
    // logs an error, which Chunky's UI shows in a dialog.
    if (!(block instanceof Sign || block instanceof WallSign
      || block instanceof HangingSign || block instanceof WallHangingSign)) {
      return block;
    }
    try {
      String material = readMaterial(block);
      String name = BlockProvider.blockName(tag);
      if (block instanceof Sign) {
        return new SafeSign(name, material,
          BlockProvider.stringToInt(BlockSpec.getPropertiesTag(tag).get("rotation"), 0));
      }
      if (block instanceof WallSign) {
        return new SafeWallSign(name, material, BlockProvider.facing(tag));
      }
      if (block instanceof HangingSign) {
        Tag properties = BlockSpec.getPropertiesTag(tag);
        return new SafeHangingSign(name, material,
          BlockProvider.stringToInt(properties.get("rotation"), 0),
          BlockProvider.stringToBoolean(properties.get("attached")));
      }
      if (block instanceof WallHangingSign) {
        return new SafeWallHangingSign(name, material, BlockProvider.facing(tag));
      }
    } catch (Throwable t) {
      // Never worse than upstream: keep the original block. Expected for some signs on
      // older Chunky snapshots (478, for example), which lack helpers used above, so say
      // it once instead of once per sign.
      if (conversionFailureLogged.compareAndSet(false, true)) {
        Log.warn("ChunkyCL: the modded sign crash fix does not work with this Chunky version"
          + " (first failed on " + namespacedName + "); signs load as in stock Chunky", t);
      }
    }
    return block;
  }

  private static final AtomicBoolean conversionFailureLogged = new AtomicBoolean();

  private static final Map<Class<?>, Field> MATERIAL_FIELDS = new ConcurrentHashMap<>();

  /**
   * Reads the private {@code material} field shared by all four sign block classes,
   * walking the superclass hierarchy so already-wrapped blocks also resolve.
   */
  private static String readMaterial(Block block) throws NoSuchFieldException {
    for (Class<?> c = block.getClass(); c != null; c = c.getSuperclass()) {
      Field field = MATERIAL_FIELDS.computeIfAbsent(c, cls -> {
        try {
          Field f = cls.getDeclaredField("material");
          f.setAccessible(true);
          return f;
        } catch (NoSuchFieldException e) {
          return null;
        }
      });
      if (field != null) {
        try {
          Object value = field.get(block);
          if (value instanceof String s) {
            return s;
          }
        } catch (IllegalAccessException ignored) {
          // fall through to the next class in the hierarchy
        }
      }
    }
    throw new NoSuchFieldException("material field not found on " + block.getClass().getName());
  }

  /** A {@link Sign} that pads short sign messages lists before entity creation. */
  public static class SafeSign extends Sign {
    public SafeSign(String name, String material, int rotation) {
      super(name, material, rotation);
    }

    @Override
    public Entity createBlockEntity(Vector3 position, CompoundTag entityTag) {
      return super.createBlockEntity(position, padSignMessages(entityTag));
    }
  }

  /** A {@link WallSign} that pads short sign messages lists before entity creation. */
  public static class SafeWallSign extends WallSign {
    public SafeWallSign(String name, String material, String facing) {
      super(name, material, facing);
    }

    @Override
    public Entity createBlockEntity(Vector3 position, CompoundTag entityTag) {
      return super.createBlockEntity(position, padSignMessages(entityTag));
    }
  }

  /** A {@link HangingSign} that pads short sign messages lists before entity creation. */
  public static class SafeHangingSign extends HangingSign {
    public SafeHangingSign(String name, String material, int rotation, boolean attached) {
      super(name, material, rotation, attached);
    }

    @Override
    public Entity createBlockEntity(Vector3 position, CompoundTag entityTag) {
      return super.createBlockEntity(position, padSignMessages(entityTag));
    }
  }

  /** A {@link WallHangingSign} that pads short sign messages lists before entity creation. */
  public static class SafeWallHangingSign extends WallHangingSign {
    public SafeWallHangingSign(String name, String material, String facing) {
      super(name, material, facing);
    }

    @Override
    public Entity createBlockEntity(Vector3 position, CompoundTag entityTag) {
      return super.createBlockEntity(position, padSignMessages(entityTag));
    }
  }
}
