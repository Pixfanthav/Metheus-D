/* SPDX-License-Identifier: GPL-3.0-only */
/* kd_venc.inc (included by kd_engine.c) -- the 32-channel VAE's encoder on the CPU, for reference and start pictures.
 * Reads <dir>/fvenc.w + fvenc.prm: conv_in, four levels of two resnets with a stride-2 convolution after the first three
 * (padded below and right), the middle (resnet, attention, resnet), norm + silu, conv_out, quant_conv.
 */
#ifndef KD_VENC_INC
#define KD_VENC_INC

/* rgb [3 x H x W] in -1..1 (H and W multiples of 16) -> the latent's mean [32 x H/8 x W/8] */
static int kd_venc_cpu(const char *dir, const float *rgb, int H, int W, float *mean) {
    if (H < 16 || W < 16 || H % 16 || W % 16) return -1;
    const double t0 = now_ms();
    char wp[640], pp[640];
    snprintf(wp, sizeof(wp), "%s/fvenc.w", dir);
    snprintf(pp, sizeof(pp), "%s/fvenc.prm", dir);
    struct stat sw, sp;
    if (stat(wp, &sw) != 0 || stat(pp, &sp) != 0 || sw.st_size <= 0 || sp.st_size <= 0) return -2;
    uint8_t *wbuf = malloc((size_t)sw.st_size);
    float *pbuf = malloc((size_t)sp.st_size);
    const size_t npix = (size_t)H * W, el = npix * 128;
    float *ba = malloc(el * 4), *bb = malloc(el * 4), *bc = malloc(el * 4);
    int r = 0;
    if (!wbuf || !pbuf || !ba || !bb || !bc) r = -3;
    else if (read_exact(wp, wbuf, (size_t)sw.st_size) != 0 || read_exact(pp, pbuf, (size_t)sp.st_size) != 0) r = -2;
    if (!r) {
        memset(ba, 0, npix * 32 * 4);
        for (int c = 0; c < 3; c++) for (size_t i = 0; i < npix; i++) ba[i * 32 + c] = rgb[c * npix + i];
        KdVdec d = { wbuf, pbuf, ba, bb, bc, H, W, 0 };
#define KD_VE_SWAP(p, q) { float *t_ = d.p; d.p = d.q; d.q = t_; }
        static const int EC[4] = { 128, 256, 512, 512 };
        kd_vd_conv(&d, d.a, d.c, 32, 128, 3, 0); KD_VE_SWAP(a, c)
        int ci = 128;
        for (int l = 0; l < 4; l++) {
            kd_vd_res(&d, ci, EC[l]);
            ci = EC[l];
            kd_vd_res(&d, ci, ci);
            if (l < 3) {
                kd_vd_conv_ex(&d, d.a, d.c, ci, ci, 3, 2, 0, ci); KD_VE_SWAP(a, c)
                d.h /= 2;
                d.w_px /= 2;
            }
        }
        kd_vd_res(&d, 512, 512);
        kd_vd_attn(&d, 512);
        kd_vd_res(&d, 512, 512);
        kd_vd_norm(&d, d.a, d.b, 512, 1e-6f, 1); KD_VE_SWAP(a, b)
        kd_vd_conv(&d, d.a, d.c, 512, 64, 3, 0); KD_VE_SWAP(a, c)
        kd_vd_conv_ex(&d, d.a, d.c, 64, 64, 1, 0, 0, 32); KD_VE_SWAP(a, c)
#undef KD_VE_SWAP
        if (d.w != wbuf + sw.st_size || (const uint8_t *)d.p != (const uint8_t *)pbuf + sp.st_size) r = -4;
        const size_t n = npix / 64;
        if (!r) for (int c = 0; c < 32; c++) for (size_t i = 0; i < n; i++) mean[c * n + i] = d.a[i * 32 + c];
        LOGI("venc CPU: %dx%d in %.2fs, err %d", W, H, (now_ms() - t0) / 1e3, r);
    }
    free(ba); free(bb); free(bc); free(wbuf); free(pbuf);
    return r;
}

#endif /* KD_VENC_INC */
