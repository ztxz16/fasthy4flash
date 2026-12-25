#include "fasthy4flash.h"
#include "weights.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <memory>
#include <setjmp.h>
#ifdef HY4_IMAGES
#include <jpeglib.h>
#include <png.h>
#endif

namespace hy {
#ifdef HY4_IMAGES
namespace {
using Bytes = std::vector<uint8_t>;
Bytes contents(const std::string &source) {
    if (source.rfind("data:image/", 0) == 0) {
        auto sep = source.find(";base64,");
        require(sep != std::string::npos && source.size() < 32u * 1024 * 1024, "Expected a base64 image");
        Bytes data;
        unsigned v = 0;
        int bits = 0;
        for (size_t i = sep + 8; i < source.size(); ++i) {
            char c = source[i];
            if (c == '=')
                break;
            int d = c >= 'A' && c <= 'Z'   ? c - 'A'
                    : c >= 'a' && c <= 'z' ? c - 'a' + 26
                    : c >= '0' && c <= '9' ? c - '0' + 52
                    : c == '+'             ? 62
                    : c == '/'             ? 63
                                           : -1;
            require(d >= 0, "Invalid base64 image");
            v = (v << 6) | unsigned(d);
            bits += 6;
            if (bits >= 8) {
                bits -= 8;
                data.push_back(uint8_t(v >> bits));
            }
        }
        return data;
    }
    std::ifstream file(source, std::ios::binary | std::ios::ate);
    auto size = file.tellg();
    require(size > 0 && size <= 32 * 1024 * 1024, "Missing or oversized image file");
    Bytes data(static_cast<size_t>(size));
    require(bool(file.seekg(0).read(reinterpret_cast<char *>(data.data()), size)), "Incomplete image file");
    return data;
}
bool valid(unsigned h, unsigned w) {
    return w > 0 && h > 0 && uint64_t(h) * w <= (48u << 20) && std::max(w, h) <= 200 * std::min(w, h);
}
struct Jpeg {
    jpeg_error_mgr errors{};
    jpeg_decompress_struct info{};
    jmp_buf failure;
    ~Jpeg() {
        if (info.mem)
            jpeg_destroy_decompress(&info);
    }
    void decode(const Bytes &src, Image &dst) {
        info.err = jpeg_std_error(&errors);
        info.client_data = this;
        errors.error_exit = [](j_common_ptr ctx) {
            longjmp(static_cast<Jpeg *>(ctx->client_data)->failure, 1);
        };
        if (setjmp(failure))
            throw std::runtime_error("Invalid JPEG");
        jpeg_create_decompress(&info);
        jpeg_mem_src(&info, src.data(), src.size());
        jpeg_read_header(&info, TRUE);
        require(valid(info.image_height, info.image_width), "Invalid image dimensions");
        info.out_color_space = JCS_RGB;
        jpeg_start_decompress(&info);
        dst.height = info.output_height;
        dst.width = info.output_width;
        dst.rgb.resize(size_t(dst.height) * dst.width * 3);
        while (info.output_scanline < info.output_height) {
            JSAMPROW row = dst.rgb.data() + info.output_scanline * dst.width * 3;
            jpeg_read_scanlines(&info, &row, 1);
        }
        jpeg_finish_decompress(&info);
    }
};
Image decode(const Bytes &src) {
    Image dst;
    if (src.size() >= 8 && png_sig_cmp(src.data(), 0, 8) == 0) {
        png_image image{};
        image.version = PNG_IMAGE_VERSION;
        std::unique_ptr<png_image, decltype(&png_image_free)> cleanup(&image, png_image_free);
        require(png_image_begin_read_from_memory(&image, src.data(), src.size()), "Invalid PNG");
        require(valid(image.height, image.width), "Invalid image dimensions");
        image.format = PNG_FORMAT_RGB;
        dst.height = image.height;
        dst.width = image.width;
        dst.rgb.resize(PNG_IMAGE_SIZE(image));
        png_color white{255, 255, 255};
        require(png_image_finish_read(&image, &white, dst.rgb.data(), 0, nullptr), "Incomplete PNG");
    } else {
        require(src.size() > 2 && src[0] == 255 && src[1] == 216, "Expected a PNG or JPEG image");
        Jpeg{}.decode(src, dst);
    }
    return dst;
}
// Separable bicubic interpolation. Widen the filter when downsampling.
Bytes axis(const Bytes &src, int rows, int from, int to) {
    float ratio = float(from) / to, scale = std::max(1.f, ratio);
    Bytes dst(size_t(rows) * to * 3);
    for (int j = 0; j < to; ++j) {
        float x = (j + .5f) * ratio - .5f;
        int begin = std::max(0, int(std::ceil(x - 2 * scale))),
            end = std::min(from - 1, int(std::floor(x + 2 * scale)));
        for (int r = 0; r < rows; ++r) {
            float v[3]{}, weight = 0;
            for (int i = begin; i <= end; ++i) {
                float a = std::abs(i - x) / scale;
                float w = a <= 1 ? 1 + a * a * (1.5f * a - 2.5f) : 2 + a * (-4 + a * (2.5f - .5f * a));
                weight += w;
                for (int c = 0; c < 3; c++)
                    v[c] += w * src[(r * from + i) * 3 + c];
            }
            for (int c = 0; c < 3; c++)
                dst[(j * rows + r) * 3 + c] = uint8_t(std::clamp(int(v[c] / weight + .5f), 0, 255));
        }
    }
    return dst;
}
} // namespace
#endif
Image loadImage(const std::string &source) {
#ifdef HY4_IMAGES
    auto input = decode(contents(source));
    auto align = [](double v) { return 32 * std::max(1, int(std::nearbyint(v / 32))); };
    int h = align(input.height), w = align(input.width);
    if (h * w > 4194304 || h * w < 4096) {
        double ratio = std::sqrt((h * w > 4194304 ? 4194304. : 4096.) / (input.height * input.width));
        auto adjust = [&](int n) {
            double x = n * ratio / 32;
            return 32 * std::max(1, int(ratio > 1 ? std::ceil(x) : std::floor(x)));
        };
        h = adjust(input.height);
        w = adjust(input.width);
    }
    require(int64_t(h) * w <= 4194304, "Image exceeds patch limit");
    if (h == input.height && w == input.width)
        return input;
    auto horizontal = axis(input.rgb, input.height, input.width, w);
    return {h, w, axis(horizontal, w, input.height, h)};
#else
    (void)source;
    throw std::runtime_error("Image support needs libpng and libjpeg at build time");
#endif
}
} // namespace hy
