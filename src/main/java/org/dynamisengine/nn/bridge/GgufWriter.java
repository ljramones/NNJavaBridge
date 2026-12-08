package org.dynamisengine.nn.bridge;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.lang.foreign.MemorySegment;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * Writes little-endian GGUF version 3 files with 32-byte alignment: typed metadata, then each tensor's data aligned.
 * Tensor data is streamed from memory segments, so large checkpoints never pass through the Java heap.
 */
public final class GgufWriter {
    private static final int ALIGNMENT = 32;

    /** A typed GGUF metadata value. */
    public record Value(int type, Object value) {
        public static Value string(String value) {
            return new Value(8, Objects.requireNonNull(value));
        }

        public static Value u32(long value) {
            if (value < 0 || value > 0xFFFF_FFFFL) {
                throw new IllegalArgumentException("uint32 out of range: " + value);
            }
            return new Value(4, value);
        }

        public static Value i32(int value) {
            return new Value(5, value);
        }

        public static Value f32(float value) {
            return new Value(6, value);
        }

        public static Value bool(boolean value) {
            return new Value(7, value);
        }

        public static Value strings(List<String> values) {
            return new Value(9, new ArrayValue(8, List.copyOf(values)));
        }

        public static Value i32s(List<? extends Number> values) {
            return new Value(9, new ArrayValue(5, List.copyOf(values)));
        }
    }

    private record ArrayValue(int elementType, List<?> values) { }

    /**
     * One tensor. {@code rows} is 1 for a vector. {@code data} holds exactly the GGML encoding of {@code ggmlType}.
     */
    public record Tensor(String name, long rows, long cols, int ggmlType, MemorySegment data) {
        public Tensor {
            Objects.requireNonNull(name);
            Objects.requireNonNull(data);
            if (data.byteSize() != bytes(ggmlType, rows, cols)) {
                throw new IllegalArgumentException(name + ": " + data.byteSize() + " bytes for a " + rows + " x " + cols
                        + " tensor of GGML type " + ggmlType);
            }
        }
    }

    private GgufWriter() {
    }

    /** Bytes of a tensor in a GGML encoding the engine reads. */
    public static long bytes(int ggmlType, long rows, long cols) {
        return switch (ggmlType) {
            case 0 -> Math.multiplyExact(Math.multiplyExact(rows, cols), 4L);
            case 2 -> blocks(rows, cols, 32, 18);
            case 12 -> blocks(rows, cols, 256, 144);
            case 14 -> blocks(rows, cols, 256, 210);
            default -> throw new IllegalArgumentException("Unsupported GGML type " + ggmlType);
        };
    }

    private static long blocks(long rows, long cols, int elements, int bytes) {
        if (cols % elements != 0) {
            throw new IllegalArgumentException("Columns must be a multiple of " + elements);
        }
        return Math.multiplyExact(Math.multiplyExact(rows, cols / elements), (long) bytes);
    }

    /** Writes metadata (in map order) and tensors (in list order) to {@code path}, replacing it. */
    public static void write(Path path, Map<String, Value> metadata, List<Tensor> tensors) throws IOException {
        var header = new ByteArrayOutputStream(1 << 20);
        i32(header, 0x46554747);
        i32(header, 3);
        i64(header, tensors.size());
        i64(header, metadata.size());
        for (var entry : metadata.entrySet()) {
            string(header, entry.getKey());
            value(header, entry.getValue());
        }
        long offset = 0;
        for (var tensor : tensors) {
            string(header, tensor.name());
            if (tensor.rows() == 1) {
                i32(header, 1);
                i64(header, tensor.cols());
            } else {
                i32(header, 2);
                i64(header, tensor.cols()); // GGUF lists the fastest-varying dimension first
                i64(header, tensor.rows());
            }
            i32(header, tensor.ggmlType());
            i64(header, offset);
            offset = align(Math.addExact(offset, tensor.data().byteSize()));
        }
        while (header.size() % ALIGNMENT != 0) {
            header.write(0);
        }
        try (var channel = FileChannel.open(path, StandardOpenOption.CREATE, StandardOpenOption.TRUNCATE_EXISTING, StandardOpenOption.WRITE)) {
            writeFully(channel, ByteBuffer.wrap(header.toByteArray()));
            var padding = ByteBuffer.allocate(ALIGNMENT);
            for (var tensor : tensors) {
                var data = tensor.data();
                for (long at = 0; at < data.byteSize(); at += 1 << 26) {
                    long length = Math.min(1 << 26, data.byteSize() - at);
                    writeFully(channel, data.asSlice(at, length).asByteBuffer());
                }
                int pad = (int) (align(data.byteSize()) - data.byteSize());
                writeFully(channel, padding.clear().limit(pad));
            }
        }
    }

    private static long align(long value) {
        return Math.addExact(value, ALIGNMENT - 1) & -ALIGNMENT;
    }

    private static void writeFully(FileChannel channel, ByteBuffer buffer) throws IOException {
        while (buffer.hasRemaining()) {
            channel.write(buffer);
        }
    }

    private static void value(ByteArrayOutputStream out, Value value) {
        i32(out, value.type());
        switch (value.type()) {
            case 4 -> i32(out, (int) (long) (Long) value.value());
            case 5 -> i32(out, (Integer) value.value());
            case 6 -> i32(out, Float.floatToRawIntBits((Float) value.value()));
            case 7 -> out.write((Boolean) value.value() ? 1 : 0);
            case 8 -> string(out, (String) value.value());
            case 9 -> {
                var array = (ArrayValue) value.value();
                i32(out, array.elementType());
                i64(out, array.values().size());
                for (Object element : array.values()) {
                    if (array.elementType() == 8) {
                        string(out, (String) element);
                    } else {
                        i32(out, Math.toIntExact(((Number) element).longValue()));
                    }
                }
            }
            default -> throw new IllegalArgumentException("Unsupported metadata type " + value.type());
        }
    }

    private static void string(ByteArrayOutputStream out, String value) {
        byte[] bytes = value.getBytes(StandardCharsets.UTF_8);
        i64(out, bytes.length);
        out.writeBytes(bytes);
    }

    private static void i32(ByteArrayOutputStream out, int value) {
        out.writeBytes(ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putInt(value).array());
    }

    private static void i64(ByteArrayOutputStream out, long value) {
        out.writeBytes(ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN).putLong(value).array());
    }
}
