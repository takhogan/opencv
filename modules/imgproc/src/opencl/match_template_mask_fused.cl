// Fused tail for ocl_matchTemplateMask_CCOEFF_NORMED.
// Replaces ~9 element-wise UMat ops with one pass over the result image:
//
//   per channel c:
//     temp_c = (img_mask_corr_c * k1_c) * (img_mask_corr_c * k2_c - 2 * img_mask2_corr_c)
//   result = result / (sqrt(norm_imgx + sum_c(temp_c)) * norm_templx)
//
// CCOEFF_CN = number of channels in img_mask_corr / img_mask2_corr (1..4).
// k1[c] = 1 / mask_sum[c], k2[c] = mask2_sum[c] / mask_sum[c].
// img_mask_corr / img_mask2_corr are CV_32FC{CCOEFF_CN}; norm_imgx and result are CV_32FC1.
// Step args are in floats (caller divides byte step by sizeof(float)).

__kernel void ccoeffMaskedNormedTail(
    __global const float * img_mask_corr,
    __global const float * img_mask2_corr,
    __global const float * norm_imgx,
    __global       float * result,
    int width, int height,
    int mc_step_floats,
    int sc_step_floats,
    float4 k1,
    float4 k2,
    float norm_templx)
{
    int x = get_global_id(0);
    int y = get_global_id(1);
    if (x >= width || y >= height) return;

    int mc_idx = mad24(y, mc_step_floats, x * CCOEFF_CN);
    int sc_idx = mad24(y, sc_step_floats, x);

    float k1_arr[4] = { k1.s0, k1.s1, k1.s2, k1.s3 };
    float k2_arr[4] = { k2.s0, k2.s1, k2.s2, k2.s3 };

    float acc = 0.0f;
    for (int c = 0; c < CCOEFF_CN; ++c)
    {
        float a = img_mask_corr [mc_idx + c];
        float b = img_mask2_corr[mc_idx + c];
        // (a*k1) * (a*k2 - 2*b)
        acc = mad(a * k1_arr[c], mad(a, k2_arr[c], -2.0f * b), acc);
    }

    float n = sqrt(norm_imgx[sc_idx] + acc);
    float r = result[sc_idx];
    result[sc_idx] = r / (n * norm_templx);
}
