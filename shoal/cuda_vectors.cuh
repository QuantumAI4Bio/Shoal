// CUDA equivalents of the OpenCL vectors and intrinsics used by docking.cl.
// The 8- and 16-byte vector layouts must match the packed NumPy arguments.
#define DEVICE __device__ __forceinline__
using uint = unsigned int;
using uchar = unsigned char;
using ulong = unsigned long long; // OpenCL ulong is 64-bit on Windows too.

struct alignas(8) ShoalFloat2 {
    float x, y;
    ShoalFloat2() = default;
    DEVICE constexpr explicit ShoalFloat2(float a) : x(a), y(a) {}
    DEVICE constexpr ShoalFloat2(float a, float b) : x(a), y(b) {}
    DEVICE ShoalFloat2& operator+=(ShoalFloat2 b) { x += b.x; y += b.y; return *this; }
    DEVICE float& operator[](int i) { return i == 0 ? x : y; }
};
struct ShoalFloat3 {
    float x, y, z;
    ShoalFloat3() = default;
    DEVICE explicit ShoalFloat3(float a) : x(a), y(a), z(a) {}
    DEVICE ShoalFloat3(float a, float b, float c) : x(a), y(b), z(c) {}
    DEVICE ShoalFloat3 operator+(ShoalFloat3 b) const { return {x+b.x, y+b.y, z+b.z}; }
    DEVICE ShoalFloat3 operator-(ShoalFloat3 b) const { return {x-b.x, y-b.y, z-b.z}; }
    DEVICE ShoalFloat3 operator*(float b) const { return {x*b, y*b, z*b}; }
    DEVICE ShoalFloat3 operator/(float b) const { return {x/b, y/b, z/b}; }
    DEVICE ShoalFloat3& operator*=(float b) { x *= b; y *= b; z *= b; return *this; }
    DEVICE float operator[](int i) const { return i == 0 ? x : i == 1 ? y : z; }
};
struct alignas(16) ShoalFloat4 {
    float x, y, z, w;
    ShoalFloat4() = default;
    DEVICE explicit ShoalFloat4(float a) : x(a), y(a), z(a), w(a) {}
    DEVICE ShoalFloat4(float a, float b, float c, float d) : x(a), y(b), z(c), w(d) {}
    DEVICE ShoalFloat4(ShoalFloat3 a, float b) : x(a.x), y(a.y), z(a.z), w(b) {}
    DEVICE ShoalFloat3 xyz() const { return {x, y, z}; }
    DEVICE void set_xyz(ShoalFloat3 a) { x = a.x; y = a.y; z = a.z; }
    DEVICE void add_xyz(ShoalFloat3 a) { x += a.x; y += a.y; z += a.z; }
    DEVICE ShoalFloat4 operator+(ShoalFloat4 b) const { return {x+b.x, y+b.y, z+b.z, w+b.w}; }
    DEVICE ShoalFloat4 operator*(float b) const { return {x*b, y*b, z*b, w*b}; }
    DEVICE ShoalFloat4& operator+=(ShoalFloat4 b) {
        x += b.x; y += b.y; z += b.z; w += b.w; return *this;
    }
    DEVICE float& operator[](int i) { return i == 0 ? x : i == 1 ? y : i == 2 ? z : w; }
};
struct ShoalFloat8 {
    float s0, s1, s2, s3, s4, s5, s6, s7;
    DEVICE constexpr ShoalFloat8(float a, float b, float c, float d,
                                 float e, float f, float g, float h)
        : s0(a), s1(b), s2(c), s3(d), s4(e), s5(f), s6(g), s7(h) {}
};
struct ShoalInt3 {
    int x, y, z;
    DEVICE explicit ShoalInt3(int a) : x(a), y(a), z(a) {}
    DEVICE ShoalInt3(int a, int b, int c) : x(a), y(b), z(c) {}
    DEVICE ShoalInt3 operator+(ShoalInt3 b) const { return {x+b.x, y+b.y, z+b.z}; }
    DEVICE ShoalInt3 operator-(int b) const { return {x-b, y-b, z-b}; }
    DEVICE ShoalInt3 operator*(int b) const { return {x*b, y*b, z*b}; }
    DEVICE ShoalInt3 operator<(ShoalInt3 b) const { return {x<b.x, y<b.y, z<b.z}; }
};
struct alignas(16) ShoalInt4 {
    int x, y, z, w;
    DEVICE ShoalInt3 xyz() const { return {x, y, z}; }
};
struct alignas(8) ShoalUint2 {
    uint x, y;
    ShoalUint2() = default;
    DEVICE explicit ShoalUint2(uint a) : x(a), y(a) {}
    DEVICE ShoalUint2(uint a, uint b) : x(a), y(b) {}
};

#define float2 ShoalFloat2
#define float3 ShoalFloat3
#define float4 ShoalFloat4
#define float8 ShoalFloat8
#define int3 ShoalInt3
#define int4 ShoalInt4
#define uint2 ShoalUint2

DEVICE float3 operator*(float a, float3 b) { return b * a; }
DEVICE float4 operator*(float a, float4 b) { return b * a; }
DEVICE bool all(int3 a) { return a.x && a.y && a.z; }
DEVICE float3 convert_float3(int3 a) { return {float(a.x), float(a.y), float(a.z)}; }
DEVICE int3 convert_int3(float3 a) { return {int(a.x), int(a.y), int(a.z)}; }
DEVICE int3 min(int3 a, int3 b) { return {min(a.x,b.x), min(a.y,b.y), min(a.z,b.z)}; }
DEVICE float clamp(float a, float lo, float hi) { return fminf(fmaxf(a,lo),hi); }
DEVICE float3 clamp(float3 a, float3 lo, float3 hi) {
    return {clamp(a.x,lo.x,hi.x), clamp(a.y,lo.y,hi.y), clamp(a.z,lo.z,hi.z)};
}
DEVICE float mix(float a, float b, float t) { return a + (b - a) * t; }
DEVICE float dot(float3 a, float3 b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
DEVICE float3 cross(float3 a, float3 b) {
    return {a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x};
}
DEVICE float3 normalize(float3 a) { return a * rsqrtf(dot(a,a)); }
DEVICE float4 normalize(float4 a) { return a * rsqrtf(dot(a.xyz(),a.xyz()) + a.w*a.w); }
DEVICE float3 fabs(float3 a) { return {fabsf(a.x), fabsf(a.y), fabsf(a.z)}; }
DEVICE int3 isgreater(float3 a, float3 b) { return {a.x>b.x, a.y>b.y, a.z>b.z}; }
DEVICE float3 select(float3 a, float3 b, int3 c) {
    return {c.x ? b.x : a.x, c.y ? b.y : a.y, c.z ? b.z : a.z};
}
DEVICE float3 vload3(int i, const float *p) {
    p += 3*i;
    return {p[0],p[1],p[2]};
}
DEVICE float4 vload4(int i, const float *p) {
    p += 4*i;
    return {p[0],p[1],p[2],p[3]};
}
DEVICE void vstore4(float4 a, int i, float *p) {
    p += 4*i;
    p[0]=a.x; p[1]=a.y; p[2]=a.z; p[3]=a.w;
}
DEVICE float shoal_sincos(float a, float *cosine) {
    float sine;
    sincosf(a, &sine, cosine);
    return sine;
}
DEVICE int get_local_id(int axis) {
    return axis == 0 ? threadIdx.x : axis == 1 ? threadIdx.y : threadIdx.z;
}
DEVICE int get_group_id(int axis) {
    return axis == 0 ? blockIdx.x : axis == 1 ? blockIdx.y : blockIdx.z;
}
DEVICE int get_global_id(int axis) {
    return get_local_id(axis) + get_group_id(axis) *
           (axis == 0 ? blockDim.x : axis == 1 ? blockDim.y : blockDim.z);
}

// Match the source's single-precision operations, including its native exp.
#define native_exp __expf
#define sqrt sqrtf
#define sin sinf
#define cos cosf
#define sincos shoal_sincos
#define fmin fminf
#define fmax fmaxf
#define as_uint __float_as_uint
#define clz __clz
#define INFINITY __int_as_float(0x7f800000)
