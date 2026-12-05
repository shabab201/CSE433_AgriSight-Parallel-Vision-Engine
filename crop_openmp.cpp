#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>
#include <iomanip>
#include <algorithm>
#include <omp.h>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

using namespace std;

struct Stats {
    long long healthy_pixels = 0;
    long long stressed_pixels = 0;
    long long soil_pixels = 0;
};


void apply_gaussian_blur(const unsigned char* src, unsigned char* dst, int w, int h, int c, bool parallel) {
    int kernel[3][3] = {{1, 2, 1}, {2, 4, 2}, {1, 2, 1}};
    #pragma omp parallel for collapse(2) if(parallel) schedule(static)
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            for (int ch = 0; ch < c; ch++) {
                int sum = 0;
                for (int ky = -1; ky <= 1; ky++) {
                    for (int kx = -1; kx <= 1; kx++) {
                        int ny = min(max(y + ky, 0), h - 1);
                        int nx = min(max(x + kx, 0), w - 1);
                        sum += src[(ny * w + nx) * c + ch] * kernel[ky + 1][kx + 1];
                    }
                }
                dst[(y * w + x) * c + ch] = sum / 16;
            }
        }
    }
}


Stats classify_crops(const unsigned char* src, unsigned char* health_out, unsigned char* gray_out, int w, int h, int c, bool parallel, int sched_type) {
    long long healthy = 0, stressed = 0, soil = 0;

    if (!parallel) {
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                int idx = (y * w + x) * c;
                int r = src[idx], g = src[idx + 1], b = src[idx + 2];
                unsigned char gray = (r + g + b) / 3;
                gray_out[y * w + x] = gray;

                int exg = 2 * g - r - b;
                if (exg > 45) {
                    healthy++;
                    health_out[idx] = 0; health_out[idx + 1] = 230; health_out[idx + 2] = 64; // Bright Green
                } else if (exg > 20) {
                    stressed++;
                    health_out[idx] = 255; health_out[idx + 1] = 214; health_out[idx + 2] = 0; // Yellow
                } else {
                    soil++;
                    health_out[idx] = gray / 2; health_out[idx + 1] = gray / 2; health_out[idx + 2] = gray / 2;
                }
            }
        }
    } else if (sched_type == 1) { 
        #pragma omp parallel for collapse(2) reduction(+:healthy,stressed,soil) schedule(dynamic, 16)
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                int idx = (y * w + x) * c;
                int r = src[idx], g = src[idx + 1], b = src[idx + 2];
                unsigned char gray = (r + g + b) / 3;
                gray_out[y * w + x] = gray;

                int exg = 2 * g - r - b;
                if (exg > 45) {
                    healthy++;
                    health_out[idx] = 0; health_out[idx + 1] = 230; health_out[idx + 2] = 64;
                } else if (exg > 20) {
                    stressed++;
                    health_out[idx] = 255; health_out[idx + 1] = 214; health_out[idx + 2] = 0;
                } else {
                    soil++;
                    health_out[idx] = gray / 2; health_out[idx + 1] = gray / 2; health_out[idx + 2] = gray / 2;
                }
            }
        }
    } else if (sched_type == 2) { 
        #pragma omp parallel for collapse(2) reduction(+:healthy,stressed,soil) schedule(guided)
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                int idx = (y * w + x) * c;
                int r = src[idx], g = src[idx + 1], b = src[idx + 2];
                unsigned char gray = (r + g + b) / 3;
                gray_out[y * w + x] = gray;

                int exg = 2 * g - r - b;
                if (exg > 45) {
                    healthy++;
                    health_out[idx] = 0; health_out[idx + 1] = 230; health_out[idx + 2] = 64;
                } else if (exg > 20) {
                    stressed++;
                    health_out[idx] = 255; health_out[idx + 1] = 214; health_out[idx + 2] = 0;
                } else {
                    soil++;
                    health_out[idx] = gray / 2; health_out[idx + 1] = gray / 2; health_out[idx + 2] = gray / 2;
                }
            }
        }
    } else { 
        #pragma omp parallel for collapse(2) reduction(+:healthy,stressed,soil) schedule(static)
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                int idx = (y * w + x) * c;
                int r = src[idx], g = src[idx + 1], b = src[idx + 2];
                unsigned char gray = (r + g + b) / 3;
                gray_out[y * w + x] = gray;

                int exg = 2 * g - r - b;
                if (exg > 45) {
                    healthy++;
                    health_out[idx] = 0; health_out[idx + 1] = 230; health_out[idx + 2] = 64;
                } else if (exg > 20) {
                    stressed++;
                    health_out[idx] = 255; health_out[idx + 1] = 214; health_out[idx + 2] = 0;
                } else {
                    soil++;
                    health_out[idx] = gray / 2; health_out[idx + 1] = gray / 2; health_out[idx + 2] = gray / 2;
                }
            }
        }
    }
    return {healthy, stressed, soil};
}


void apply_sobel_edges(const unsigned char* gray, unsigned char* edge_out, int w, int h, int c, bool parallel) {
    int gx[3][3] = {{-1, 0, 1}, {-2, 0, 2}, {-1, 0, 1}};
    int gy[3][3] = {{-1, -2, -1}, {0, 0, 0}, {1, 2, 1}};

    #pragma omp parallel for collapse(2) if(parallel) schedule(static)
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            int sum_x = 0, sum_y = 0;
            for (int ky = -1; ky <= 1; ky++) {
                for (int kx = -1; kx <= 1; kx++) {
                    int ny = min(max(y + ky, 0), h - 1);
                    int nx = min(max(x + kx, 0), w - 1);
                    int val = gray[ny * w + nx];
                    sum_x += val * gx[ky + 1][kx + 1];
                    sum_y += val * gy[ky + 1][kx + 1];
                }
            }
            int mag = min(255, (int)sqrt(sum_x * sum_x + sum_y * sum_y));
            int idx = (y * w + x) * c;
            edge_out[idx] = 0;
            edge_out[idx + 1] = mag;       
            edge_out[idx + 2] = mag / 2;
        }
    }
}

double run_full_pipeline(const unsigned char* img, unsigned char* blur_buf, unsigned char* health_out, unsigned char* gray_buf, unsigned char* edge_out, int w, int h, int c, int batch, bool parallel, int threads, int sched_type, Stats &out_stats) {
    if (parallel) omp_set_num_threads(threads);
    double t0 = omp_get_wtime();

    for (int b = 0; b < batch; b++) {
        apply_gaussian_blur(img, blur_buf, w, h, c, parallel);
        out_stats = classify_crops(blur_buf, health_out, gray_buf, w, h, c, parallel, sched_type);
        apply_sobel_edges(gray_buf, edge_out, w, h, c, parallel);
    }

    return omp_get_wtime() - t0;
}

int main(int argc, char* argv[]) {

    string input_file = (argc > 1) ? argv[1] : "field.jpg";

    int width, height, channels;
    unsigned char* img = stbi_load(input_file.c_str(), &width, &height, &channels, 3);
    if (!img) {
        cout << "Error: Could not load '" << input_file << "'!" << endl;
        return 1;
    }
    channels = 3;
    int batch_size = 20; 
    long long total_pixels = (long long)width * height;

    unsigned char* blur_buf = new unsigned char[total_pixels * 3];
    unsigned char* health_out = new unsigned char[total_pixels * 3];
    unsigned char* gray_buf = new unsigned char[total_pixels];
    unsigned char* edge_out = new unsigned char[total_pixels * 3];

    ofstream csv("benchmark_results.csv");
    csv << "Threads,ExecutionTime,Speedup,Efficiency\n";

    cout << fixed << setprecision(4);
    cout << "Processing File: " << input_file << " (" << width << "x" << height << ")\n";

    Stats serial_stats, parallel_stats;
    double serial_time = run_full_pipeline(img, blur_buf, health_out, gray_buf, edge_out, width, height, channels, batch_size, false, 1, 0, serial_stats);
    csv << "1," << serial_time << ",1.00,100.00\n";

    int thread_list[] = {2, 4, 8};
    for (int t : thread_list) {
        double p_time = run_full_pipeline(img, blur_buf, health_out, gray_buf, edge_out, width, height, channels, batch_size, true, t, 0, parallel_stats);
        double speedup = serial_time / p_time;
        double eff = (speedup / t) * 100.0;
        csv << t << "," << p_time << "," << speedup << "," << eff << "\n";
    }
    csv.close();

    ofstream sched_csv("scheduling_results.csv");
    sched_csv << "Policy,Time\n";
    Stats dummy;
    double t_static = run_full_pipeline(img, blur_buf, health_out, gray_buf, edge_out, width, height, channels, batch_size, true, 8, 0, dummy);
    double t_dynamic = run_full_pipeline(img, blur_buf, health_out, gray_buf, edge_out, width, height, channels, batch_size, true, 8, 1, dummy);
    double t_guided = run_full_pipeline(img, blur_buf, health_out, gray_buf, edge_out, width, height, channels, batch_size, true, 8, 2, dummy);
    sched_csv << "Static," << t_static << "\nDynamic," << t_dynamic << "\nGuided," << t_guided << "\n";
    sched_csv.close();

    double healthy_pct = (double)parallel_stats.healthy_pixels / total_pixels * 100.0;
    double stressed_pct = (double)parallel_stats.stressed_pixels / total_pixels * 100.0;
    double soil_pct = (double)parallel_stats.soil_pixels / total_pixels * 100.0;

    stbi_write_jpg("crop_health_map.jpg", width, height, 3, health_out, 90);
    stbi_write_jpg("crop_edges.jpg", width, height, 3, edge_out, 90);

    ofstream json("results.json");
    json << "{\n";
    json << "  \"input_image\": \"" << input_file << "\",\n";
    json << "  \"resolution\": \"" << width << " x " << height << "\",\n";
    json << "  \"batch_size\": " << batch_size << ",\n";
    json << "  \"healthy_pct\": " << healthy_pct << ",\n";
    json << "  \"stressed_pct\": " << stressed_pct << ",\n";
    json << "  \"soil_pct\": " << soil_pct << ",\n";
    json << "  \"serial_time\": " << serial_time << ",\n";
    json << "  \"best_parallel_time\": " << t_static << ",\n";
    json << "  \"max_speedup\": " << (serial_time / t_static) << ",\n";
    json << "  \"sched_static\": " << t_static << ",\n";
    json << "  \"sched_dynamic\": " << t_dynamic << ",\n";
    json << "  \"sched_guided\": " << t_guided << "\n";
    json << "}\n";
    json.close();

    stbi_image_free(img);
    delete[] blur_buf; delete[] health_out; delete[] gray_buf; delete[] edge_out;
    return 0;
}