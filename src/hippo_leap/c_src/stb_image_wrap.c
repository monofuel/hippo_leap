#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_STDIO
#define STBI_NO_HDR
#include "stb_image.h"

#ifdef __cplusplus
extern "C" {
#endif

unsigned char* hippo_stbi_load_rgb_from_memory(const unsigned char* buffer, int len,
                                               int* out_w, int* out_h) {
    int comp = 0;
    return stbi_load_from_memory(buffer, len, out_w, out_h, &comp, 3);
}

const char* hippo_stbi_failure_reason(void) {
    return stbi_failure_reason();
}

void hippo_stbi_image_free(void* ptr) {
    stbi_image_free(ptr);
}

#ifdef __cplusplus
}
#endif
