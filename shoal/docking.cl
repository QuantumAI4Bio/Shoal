// OpenCL kernels for receptor grids, pose relaxation, ranking, and filtering.
// The Python engine supplies packed arrays and builds scoring variants.
//
// Double-sided ligand pair lists let a lane compute the complete gradient of
// its atom without atomics. The energy counts half of each intraligand term.
#define WIDTH 32
#define TILE 5
#define TILE_LANES 128
#define MAX_ATOMS 128
#define MAX_TORSIONS 32
#define MAX_PARAMETERS (6 + MAX_TORSIONS)
#define CUTOFF2 64.0f
#define RANK_BLOCK 1024
#define RANK_LANES 256
#define BLOCKED_WORDS 20

#if defined(SHOAL_AD4) || defined(SHOAL_DKOES_SCORING)
#define SHOAL_CHARGES
#endif

#ifdef SHOAL_VINARDO
constant float RADII[17] = {
    2.0f, 2.0f, 1.7f, 1.7f, 1.7f, 1.7f, 1.6f, 1.6f, 1.6f, 1.6f,
    2.0f, 2.1f, 1.5f, 1.8f, 2.0f, 2.2f, 1.2f
};
#else
constant float RADII[] = {
    1.9f, 1.9f, 1.8f, 1.8f, 1.8f, 1.8f, 1.7f, 1.7f, 1.7f, 1.7f,
    2.0f, 2.1f, 1.5f, 1.8f, 2.0f, 2.2f, 1.2f
#ifdef SHOAL_DKOES_SCORING
    , 1.9f, 1.2f, 1.2f, 1.2f, 1.2f, 1.2f
#endif
};
#endif

#ifndef VINA_GAUSS1
#define VINA_GAUSS1 -0.035579f
#define VINA_GAUSS2 -0.005156f
#define VINA_REPULSION 0.840245f
#define VINA_HYDROPHOBIC -0.035069f
#define VINA_HBOND -0.587439f
#endif

// Identify atom types eligible for the hydrophobic contact term.
inline int hydrophobic(int t) {
    return t == 0 || (t >= 12 && t <= 15);
}
// Identify hydrogen-bond donors, including the metal donor type.
inline int donor(int t) {
#ifdef SHOAL_DKOES_SCORING
    if (t >= 18) return 1;
#endif
    return t == 3 || t == 5 || t == 7 || t == 9 || t == 16;
}
// Identify atom types eligible to accept a hydrogen bond.
inline int acceptor(int t) {
    return t == 4 || t == 5 || t == 8 || t == 9;
}

// Evaluate the active empirical contact function.
// The returned pair contains the weighted energy and its radial derivative.
inline float2 contact(float r, int t1, int t2) {
    float d = r - RADII[t1] - RADII[t2];
#if defined(SHOAL_DKOES_SCORING) || defined(SHOAL_DKOES_FAST)
#ifdef SHOAL_DKOES_FAST
    const float vdw_weight = 0.008962f, hbond_weight = 0.387739f;
#else
    const float vdw_weight = 0.009900f, hbond_weight = -0.153055f;
#endif
    const float hbond_good = -0.7f;
    float ratio = (RADII[t1] + RADII[t2]) / fmax(r, 1e-6f);
    float ratio2 = ratio * ratio, ratio4 = ratio2 * ratio2;
    float vdw = ratio4 * (ratio4 - 2.0f);
    float2 result = (float2)(vdw_weight * fmin(vdw, 100.0f), 0.0f);
    if (vdw < 100.0f)
        result.y = 8.0f * vdw_weight * ratio4 * (1.0f - ratio4) / r;
#else
    float overlap = fmin(d, 0.0f);
#ifdef SHOAL_VINARDO
    float g1 = -0.045f * native_exp(-1.5625f * d * d);
    float2 result = (float2)(
        g1 + 0.8f * overlap * overlap,
        -3.125f * d * g1 + 1.6f * overlap
    );
    const float hydrophobic_good = 0.0f, hydrophobic_bad = 2.5f;
    const float hydrophobic_weight = -0.035f;
    const float hbond_good = -0.6f, hbond_weight = -0.6f;
#else
    float far = d - 3.0f;
    float g1 = VINA_GAUSS1 * native_exp(-4.0f * d * d);
    float g2 = VINA_GAUSS2 * native_exp(-0.25f * far * far);
    float2 result = (float2)(
        g1 + g2 + VINA_REPULSION * overlap * overlap,
        -8.0f * d * g1 - 0.5f * far * g2 + (2.0f * VINA_REPULSION) * overlap
    );
    const float hydrophobic_good = 0.5f, hydrophobic_bad = 1.5f;
    const float hydrophobic_weight = VINA_HYDROPHOBIC;
    const float hbond_good = -0.7f, hbond_weight = VINA_HBOND;
#endif
    if (hydrophobic(t1) && hydrophobic(t2)) {
        float span = hydrophobic_bad - hydrophobic_good;
        result.x += hydrophobic_weight * clamp((hydrophobic_bad - d) / span, 0.0f, 1.0f);
        if (d > hydrophobic_good && d < hydrophobic_bad) result.y -= hydrophobic_weight / span;
    }
#endif
    if ((donor(t1) && acceptor(t2)) || (donor(t2) && acceptor(t1))) {
        result.x += hbond_weight * clamp(d / hbond_good, 0.0f, 1.0f);
        if (d > hbond_good && d < 0.0f) result.y += hbond_weight / hbond_good;
    }
    return result;
}

#ifdef SHOAL_DKOES_SCORING
#define DKOES_CHARGE_MAP 23

// smina solvation parameter and volume. The final entries distinguish
// aromatic carbon and each of the metals packed by the host.
constant float2 DKOES_SOLVATION[DKOES_CHARGE_MAP] = {
    (float2)(-0.00143f, 33.51030f), (float2)(-0.00143f, 33.51030f),
    (float2)(-0.00162f, 22.44930f), (float2)(-0.00162f, 22.44930f),
    (float2)(-0.00162f, 22.44930f), (float2)(-0.00162f, 22.44930f),
    (float2)(-0.00251f, 17.15730f), (float2)(-0.00251f, 17.15730f),
    (float2)(-0.00251f, 17.15730f), (float2)(-0.00251f, 17.15730f),
    (float2)(-0.00214f, 33.51030f), (float2)(-0.00110f, 38.79240f),
    (float2)(-0.00110f, 15.44800f), (float2)(-0.00110f, 35.82350f),
    (float2)(-0.00110f, 42.56610f), (float2)(-0.00110f, 55.05850f),
    (float2)(-0.00110f, 22.44930f), (float2)(-0.00052f, 33.51030f),
    (float2)(-0.00110f,  1.56000f), (float2)(-0.00110f,  2.14000f),
    (float2)(-0.00110f,  1.70000f), (float2)(-0.00110f,  2.77000f),
    (float2)(-0.00110f,  1.84000f)
};

// Evaluate the distance factor shared by the dkoes solvation terms.
inline float dkoes_distance_factor(float r2) {
    return 0.048934f * native_exp(-r2 / (7.2f * 7.2f));
}

// Evaluate the dkoes solvation energy and radial derivative for a pair.
inline float2 dkoes_solvation(float r, int t1, int t2, float q1, float q2) {
    float2 a = DKOES_SOLVATION[t1], b = DKOES_SOLVATION[t2];
    float energy = ((a.x + 0.01097f * fabs(q1)) * b.y +
                    (b.x + 0.01097f * fabs(q2)) * a.y) * dkoes_distance_factor(r * r);
    return (float2)(energy, -2.0f * r * energy / (7.2f * 7.2f));
}
#endif

#ifdef SHOAL_AD4
#define INTRA_CUTOFF2 (20.48f * 20.48f)
#define AD4_ELECTROSTATIC 20
#define AD4_DESOLVATION 21

// AutoDock4 radius, well depth, hydrogen-bond depth and radius, solvation,
// and volume. Order matches the AD4 map types on the host.
constant float8 AD4_PARAMETERS[20] = {
    (float8)(2.000f, 0.150f,  0.0f, 0.0f, -0.00143f, 33.51030f, 0, 0), // C
    (float8)(2.000f, 0.150f,  0.0f, 0.0f, -0.00052f, 33.51030f, 0, 0), // A
    (float8)(1.750f, 0.160f,  0.0f, 0.0f, -0.00162f, 22.44930f, 0, 0), // N
    (float8)(1.600f, 0.200f,  0.0f, 0.0f, -0.00251f, 17.15730f, 0, 0), // O
    (float8)(2.100f, 0.200f,  0.0f, 0.0f, -0.00110f, 38.79240f, 0, 0), // P
    (float8)(2.000f, 0.200f,  0.0f, 0.0f, -0.00214f, 33.51030f, 0, 0), // S
    (float8)(1.000f, 0.020f,  0.0f, 0.0f,  0.00051f,  0.00000f, 0, 0), // H
    (float8)(1.545f, 0.080f,  0.0f, 0.0f, -0.00110f, 15.44800f, 0, 0), // F
    (float8)(2.360f, 0.550f,  0.0f, 0.0f, -0.00110f, 55.05850f, 0, 0), // I
    (float8)(1.750f, 0.160f, -5.0f, 1.9f, -0.00162f, 22.44930f, 0, 0), // NA
    (float8)(1.600f, 0.200f, -5.0f, 1.9f, -0.00251f, 17.15730f, 0, 0), // OA
    (float8)(2.000f, 0.200f, -1.0f, 2.5f, -0.00214f, 33.51030f, 0, 0), // SA
    (float8)(1.000f, 0.020f,  1.0f, 0.0f,  0.00051f,  0.00000f, 0, 0), // HD
    (float8)(0.650f, 0.875f,  0.0f, 0.0f, -0.00110f,  1.56000f, 0, 0), // Mg
    (float8)(0.650f, 0.875f,  0.0f, 0.0f, -0.00110f,  2.14000f, 0, 0), // Mn
    (float8)(0.740f, 0.550f,  0.0f, 0.0f, -0.00110f,  1.70000f, 0, 0), // Zn
    (float8)(0.990f, 0.550f,  0.0f, 0.0f, -0.00110f,  2.77000f, 0, 0), // Ca
    (float8)(0.650f, 0.010f,  0.0f, 0.0f, -0.00110f,  1.84000f, 0, 0), // Fe
    (float8)(2.045f, 0.276f,  0.0f, 0.0f, -0.00110f, 35.82350f, 0, 0), // Cl
    (float8)(2.165f, 0.389f,  0.0f, 0.0f, -0.00110f, 42.56610f, 0, 0)  // Br
};

// Evaluate direct AutoDock4 pair energy and its radial derivative.
inline float2 ad4_contact(float r, int t1, int t2, float q1, float q2) {
    float8 a = AD4_PARAMETERS[t1], b = AD4_PARAMETERS[t2];
    const float sigma2 = 3.6f * 3.6f;
    float solv = (a.s4 + 0.01097f * fabs(q1)) * b.s5 +
                 (b.s4 + 0.01097f * fabs(q2)) * a.s5;
    solv *= 0.1322f * native_exp(-0.5f * r * r / sigma2);

    const float diel_scale = 86.9525f;
    const float diel_decay = diel_scale * 0.003627f;
    float exp_term = 7.7839f * native_exp(-diel_decay * r);
    float fraction = 1.0f / (1.0f + exp_term);
    float dielectric = -8.5525f + diel_scale * fraction;
    float inverse = 1.0f / (r * dielectric);
    float charge = 0.1406f * 332.0f * q1 * q2;
    float2 result = (float2)(solv + charge * fmin(inverse, 100.0f), -r * solv / sigma2);
    if (inverse < 100.0f) {
        float diel_gradient = diel_scale * diel_decay * exp_term * fraction * fraction;
        result.y -= charge * inverse * inverse * (dielectric + r * diel_gradient);
    }

    if (r * r < CUTOFF2) {
        float hb = -a.s2 * b.s2;
        float optimal = hb > 0.0f ? a.s3 + b.s3 : a.s0 + b.s0;
        float shifted = r + clamp(optimal - r, -0.25f, 0.25f);
        float ratio2 = (optimal / shifted) * (optimal / shifted);
        float ratio6 = ratio2 * ratio2 * ratio2;
        float ratio12 = ratio6 * ratio6;
        float repulsive, attractive, power, weight;
        if (hb > 0.0f) {
            repulsive = 5.0f * hb * ratio12;
            attractive = 6.0f * hb * ratio6 * ratio2 * ratio2;
            power = 10.0f;
            weight = 0.1209f;
        } else {
            float depth = sqrt(a.s1 * b.s1);
            repulsive = depth * ratio12;
            attractive = 2.0f * depth * ratio6;
            power = 6.0f;
            weight = 0.1662f;
        }
        float energy = repulsive - attractive;
        result.x += weight * fmin(100000.0f, energy);
        if (energy < 100000.0f && fabs(r - optimal) > 0.25f)
            result.y += weight * (power * attractive - 12.0f * repulsive) / shifted;
    }
    return result;
}
#else
#define INTRA_CUTOFF2 CUTOFF2
#endif

// Flatten a grid coordinate with X as the fastest-moving index.
inline int index3(int3 p, int3 n) {
    return p.x + n.x * (p.y + n.y * p.z);
}

// Recover X, Y, and Z indices from a flattened grid index.
inline int3 point3(int i, int3 n) {
    return (int3)(i % n.x, (i / n.x) % n.y, i / (n.x * n.y));
}

// Fill one receptor grid tile for one atom type per workgroup.
// Lanes reuse the tile's receptor atoms from local memory.
__attribute__((reqd_work_group_size(TILE_LANES, 1, 1)))
kernel void make_maps(
    global const float4 *receptor, global const int *tile_offsets,
    global const int *tile_atoms, global float *maps, global const int *types,
    float4 origin, float spacing, int4 dims, int4 tiles
#ifdef SHOAL_DKOES_SCORING
    , global const float *receptor_charges
#endif
) {
    int lane = get_local_id(0);
    int tile = get_global_id(1);
    int type = types[get_global_id(2)];
    int3 base = point3(tile, tiles.xyz) * TILE;
    int3 point = base + point3(lane, (int3)(TILE));
    int valid = lane < TILE * TILE * TILE && all(point < dims.xyz);
    float3 xyz = origin.xyz + convert_float3(point) * spacing;
    int begin = tile_offsets[tile], end = tile_offsets[tile + 1];
    local float4 atoms[TILE_LANES];
#ifdef SHOAL_DKOES_SCORING
    local float charges[TILE_LANES];
#endif
    float total = 0.0f;
    for (int start = begin; start < end; start += TILE_LANES) {
        if (start + lane < end) {
            int atom = tile_atoms[start + lane];
            atoms[lane] = receptor[atom];
#ifdef SHOAL_DKOES_SCORING
            charges[lane] = receptor_charges[atom];
#endif
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (valid) {
            int count = min(TILE_LANES, end - start);
            for (int j = 0; j < count; ++j) {
                float4 other = atoms[j];
                float3 delta = xyz - other.xyz;
                float r2 = dot(delta, delta);
                if (r2 < CUTOFF2) {
                    int other_type = (int)other.w;
#ifdef SHOAL_DKOES_SCORING
                    // Charge-dependent ligand solvation factors into one
                    // common receptor grid plus the typed, zero-charge grids.
                    if (type == DKOES_CHARGE_MAP)
                        total += 0.01097f * DKOES_SOLVATION[other_type].y * dkoes_distance_factor(r2);
                    else {
                        float r = sqrt(r2);
                        total += contact(r, type, other_type).x +
                                 dkoes_solvation(r, type, other_type, 0.0f, charges[j]).x;
                    }
#else
                    total += contact(sqrt(r2), type, other_type).x;
#endif
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (valid) maps[type * dims.w + index3(point, dims.xyz)] = total;
}

// Interpolate the eight grid corners and return the Cartesian gradient in XYZ
// and energy in W.
inline float4 interpolate_map(
    int type, global const float *maps, int4 dims, int3 p, float3 f, float inverse_spacing
) {
    int base = type * dims.w + index3(p, dims.xyz);
    int dy = dims.x, dz = dims.x * dims.y;
    float a = maps[base],          b = maps[base + 1];
    float c = maps[base + dy],     d = maps[base + dy + 1];
    float e = maps[base + dz],     g = maps[base + dz + 1];
    float h = maps[base + dy + dz], i = maps[base + dy + dz + 1];
    float ab = mix(a, b, f.x), cd = mix(c, d, f.x);
    float eg = mix(e, g, f.x), hi = mix(h, i, f.x);
    float bottom = mix(ab, cd, f.y), top = mix(eg, hi, f.y);
    float energy = mix(bottom, top, f.z);
    float3 grad = (float3)(
        mix(mix(b - a, d - c, f.y), mix(g - e, i - h, f.y), f.z),
        mix(cd - ab, hi - eg, f.z),
        top - bottom
    ) * inverse_spacing;
    return (float4)(grad, energy);
}

// Read the search grid at a point, soften clashes, and add the box penalty.
inline float4 map_gradient(
    float3 point, int type, global const float *maps, int4 dims,
    float4 origin, float inverse_spacing
#ifdef SHOAL_DKOES_SCORING
    , float charge
#endif
) {
    float3 u = (point - origin.xyz) * inverse_spacing;
    float3 v = clamp(u, (float3)(0), convert_float3(dims.xyz - 1));
    int3 p = min(convert_int3(v), dims.xyz - 2);
    float3 fractions = v - convert_float3(p);
    float4 sample = interpolate_map(type, maps, dims, p, fractions, inverse_spacing);
#ifdef SHOAL_DKOES_SCORING
    sample += fabs(charge) * interpolate_map(DKOES_CHARGE_MAP, maps, dims, p,
                                            fractions, inverse_spacing);
#endif
    float3 grad = sample.xyz;
    float energy = sample.w;
    // Moderate early clashes to allow initially overlapping poses to relax.
    float attenuation = 10.0f / (10.0f + fmax(energy, 0.0f));
    energy *= attenuation;
    grad *= attenuation * attenuation;
    float3 outside = (u - v) / inverse_spacing;
    grad = select(grad, 25.0f * outside, isgreater(fabs(outside), (float3)(0)));
    energy += 12.5f * dot(outside, outside);
    return (float4)(grad, energy);
}

#ifdef SHOAL_AD4
// Cap positive energy smoothly and scale its gradient by the chain rule.
inline float4 soften_positive(float4 sample, float limit) {
    float factor = limit / (limit + fmax(sample.w, 0.0f));
    return (float4)(sample.xyz * (factor * factor), sample.w * factor);
}

// Combine AutoGrid4 affinity, electrostatic, and desolvation samples.
// The exact flag disables the additional softening used during search.
inline float4 ad4_map_gradient(
    float3 point, int type, float charge, global const float *maps, int4 dims,
    float4 origin, float inverse_spacing, int exact
) {
    float3 u = (point - origin.xyz) * inverse_spacing;
    float3 v = clamp(u, (float3)(0), convert_float3(dims.xyz - 1));
    int3 p = min(convert_int3(v), dims.xyz - 2);
    float3 f = v - convert_float3(p);
    float4 affinity = interpolate_map(type, maps, dims, p, f, inverse_spacing);
    float4 electrostatic = interpolate_map(AD4_ELECTROSTATIC, maps, dims, p, f, inverse_spacing);
    float4 desolvation = interpolate_map(AD4_DESOLVATION, maps, dims, p, f, inverse_spacing);
    float4 result = soften_positive(affinity, 1000.0f) +
                    charge * soften_positive(electrostatic, 1000.0f) +
                    fabs(charge) * soften_positive(desolvation, 1000.0f);
    if (!exact) result = soften_positive(result, 10.0f);
    float3 outside = (u - v) / inverse_spacing;
    result.xyz = select(result.xyz, 25.0f * outside, isgreater(fabs(outside), (float3)(0)));
    result.w += 12.5f * dot(outside, outside);
    return result;
}
#endif

// Evaluate direct contacts with rigid receptor atoms in the local tile.
// Return the Cartesian gradient and energy, including the box penalty.
inline float4 receptor_gradient(
    float3 point, int type, global const float4 *receptor,
    global const int *tile_offsets, global const int *tile_atoms,
    float4 origin, float inverse_spacing, int4 dims, int4 tiles
#ifdef SHOAL_DKOES_SCORING
    , float charge, global const float *receptor_charges
#endif
) {
    float3 lower = origin.xyz;
    float3 upper = lower + convert_float3(dims.xyz - 1) / inverse_spacing;
    float3 boundary = clamp(point, lower, upper);
    int3 cell = min(convert_int3((boundary - lower) * (inverse_spacing / TILE)),
                    tiles.xyz - 1);
    int tile = index3(cell, tiles.xyz);
    float4 result = (float4)(0);
    // Tile contacts are chosen for the box. For a point outside the box,
    // evaluate on its boundary and add a differentiable wall.
    for (int j = tile_offsets[tile]; j < tile_offsets[tile + 1]; ++j) {
        int index = tile_atoms[j];
        float4 atom = receptor[index];
        float3 delta = boundary - atom.xyz;
        float r2 = dot(delta, delta);
        if (r2 < CUTOFF2) {
            float r = sqrt(fmax(r2, 1e-12f));
            float2 value = contact(r, type, (int)atom.w);
#ifdef SHOAL_DKOES_SCORING
            value += dkoes_solvation(r, type, (int)atom.w, charge, receptor_charges[index]);
#endif
            result += (float4)(delta * (value.y / r), value.x);
        }
    }
    float3 outside = point - boundary;
    result.xyz = select(result.xyz, 25.0f * outside, isgreater(fabs(outside), (float3)(0)));
    result.w += 12.5f * dot(outside, outside);
    return result;
}

#if defined(SHOAL_FLEX) && !defined(SHOAL_AD4)
// Evaluate contacts between one moving side-chain atom and its allowed rigid neighbors.
inline float4 sidechain_gradient(
    float3 point, int type, int sidechain_atom, global const float4 *receptor,
    global const int *flex_offsets, global const int *flex_neighbors
#ifdef SHOAL_DKOES_SCORING
    , float charge, global const float *receptor_charges
#endif
) {
    float4 result = (float4)(0);
    for (int j = flex_offsets[sidechain_atom]; j < flex_offsets[sidechain_atom + 1]; ++j) {
        int index = flex_neighbors[j];
        float4 atom = receptor[index];
        float3 delta = point - atom.xyz;
        float r2 = dot(delta, delta);
        if (r2 < CUTOFF2) {
            float r = sqrt(fmax(r2, 1e-12f));
            float2 value = contact(r, type, (int)atom.w);
#ifdef SHOAL_DKOES_SCORING
            value += dkoes_solvation(r, type, (int)atom.w, charge, receptor_charges[index]);
#endif
            result += (float4)(delta * (value.y / r), value.x);
        }
    }
    return result;
}
#endif

// Rotate a point about a unit axis using the supplied cosine and sine.
inline float3 turn(float3 point, float3 axis, float2 cs) {
    return point * cs.x + cross(axis, point) * cs.y +
           axis * (dot(axis, point) * (1.0f - cs.x));
}

// Apply a unit quaternion in XYZ, scalar order to a point.
inline float3 rotate(float4 q, float3 point) {
    float3 twist = 2.0f * cross(q.xyz, point);
    return point + q.w * twist + cross(q.xyz, twist);
}

// Apply a world-frame rotation update and renormalize the quaternion.
inline float4 rotation_step(float4 q, float3 delta) {
    float angle2 = dot(delta, delta);
    if (angle2 < 1e-16f) return q;
    float angle = sqrt(angle2);
    float3 axis = delta * (sin(0.5f * angle) / angle);
    float w = cos(0.5f * angle);
    return normalize((float4)(w * q.xyz + q.w * axis + cross(axis, q.xyz),
                              w * q.w - dot(axis, q.xyz)));
}

// Apply nested torsions from the inside out, then transform ligand atoms
// into the receptor frame. Flexible receptor atoms skip the rigid-body transform.
inline float3 transform_atom(
    int i, global const float4 *base, global const uint *membership,
    global const int2 *axes, global const float4 *unit_axes,
    local const float2 *trig, local const float *p
#ifdef SHOAL_FLEX
    , int ligand_atoms
#endif
#if MAX_TORSIONS > WIDTH
    , int atoms, int torsions
#endif
) {
    float3 point = base[i].xyz;
#if MAX_TORSIONS > WIDTH
    for (int word = (torsions - 1) / 32; word >= 0; --word) {
        uint mask = membership[word * atoms + i];
#else
    uint mask = membership[i];
#endif
    // Inner rotations act first when applied to a point in the input frame.
    while (mask) {
        int bit = 31 - clz(mask);
#if MAX_TORSIONS > WIDTH
        int j = 32 * word + bit;
#else
        int j = bit;
#endif
        int pivot = axes[j].x;
        float3 center = base[pivot].xyz;
        point = center + turn(point - center, unit_axes[j].xyz, trig[j]);
        mask ^= (1u << bit);
    }
#if MAX_TORSIONS > WIDTH
    }
#endif
#ifdef SHOAL_FLEX
    if (i >= ligand_atoms) return point;
#endif
    return rotate(vload4(0, p + 3), point) + vload3(0, p);
}

// Each work-item checks one pose pair. Near the cutoff, leave the decision
// to the host so a different float32 summation order cannot flip it.
kernel void pose_conflicts(
    global const float4 *coords, global const int *heavy,
    global const int *order, global const int *references,
    global uchar *conflicts, int atoms, int heavy_atoms, int previous,
    int rows, int columns, int start, float squared_cutoff, float tolerance
) {
    int col = get_global_id(0), row = get_global_id(1);
    if (row >= rows || col >= columns) return;
    int output = row * columns + col;
    if (col >= previous + row) {
        conflicts[output] = 0;
        return;
    }
    int a = order[start + row] * atoms;
    int b = (col < previous ? references[col] : order[start + col - previous]) * atoms;
    float distance2 = 0.0f;
    for (int k = 0; k < heavy_atoms; ++k) {
        int i = heavy[k];
        float3 d = coords[a + i].xyz - coords[b + i].xyz;
        distance2 += dot(d, d);
    }
    conflicts[output] = distance2 < squared_cutoff - tolerance ? 1
        : (!isfinite(distance2) || distance2 <= squared_cutoff + tolerance ? 2 : 0);
}

// A key orders finite float scores and breaks ties by original pose index.
static ulong score_key(float score, uint index) {
    uint raw = as_uint(score);
    if ((raw & 0x7fffffffu) == 0u)
        raw = 0u;
    uint ordered = raw ^ (raw & 0x80000000u ? 0xffffffffu : 0x80000000u);
    return ((ulong)ordered << 32) | (ulong)index;
}

// Convert scores to stable keys and sort each block in local memory.
__attribute__((reqd_work_group_size(RANK_LANES, 1, 1)))
kernel void rank_blocks(global const float *scores, global ulong *keys, int count) {
    local ulong block[RANK_BLOCK];
    int lane = get_local_id(0);
    int start = get_group_id(0) * RANK_BLOCK;
    for (int i = lane; i < RANK_BLOCK; i += RANK_LANES) {
        int index = start + i;
        block[i] = index < count ? score_key(scores[index], index) : (ulong)(-1);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int width = 2; width <= RANK_BLOCK; width *= 2) {
        for (int stride = width / 2; stride > 0; stride /= 2) {
            for (int pair = lane; pair < RANK_BLOCK / 2; pair += RANK_LANES) {
                int left = pair + (pair / stride) * stride;
                int right = left + stride;
                ulong a = block[left], b = block[right];
                if (((left & width) == 0 && a > b) || ((left & width) != 0 && a < b)) {
                    block[left] = b;
                    block[right] = a;
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }
    for (int i = lane; i < RANK_BLOCK; i += RANK_LANES)
        keys[start + i] = block[i];
}

// Merge adjacent sorted runs by finding each key's rank in the opposite run.
kernel void merge_ranks(global const ulong *input, global ulong *output, int width) {
    int index = get_global_id(0);
    int group = index / (2 * width);
    int offset = index - 2 * width * group;
    int side = offset >= width;
    int peer = 2 * width * group + (side ? 0 : width);
    ulong target = input[index];
    int lo = 0, hi = width;

    // Stable merges use lower bound in the right run and upper bound in the left.
    // The distinction is only needed for identical padding keys.
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        ulong other = input[peer + mid];
        if (other < target || (side && other == target))
            lo = mid + 1;
        else
            hi = mid;
    }
    output[2 * width * group + offset - side * width + lo] = target;
}

// Each row is one possible winner. It marks later poses this winner can reject.
// A word of candidates is computed by 32 work-items and packed in local memory.
__attribute__((reqd_work_group_size(32, 4, 1)))
kernel void compare_poses(
    global const float4 *coords, global const int *heavy, global const ulong *order,
    global const int *selection, global uint2 *conflicts, int atoms, int heavy_atoms,
    int rows, int words, int start, float cutoff, float tolerance, int base
) {
    int lane = get_local_id(0), slot = get_local_id(1) * 32;
    int candidate = get_global_id(0), pivot = get_global_id(1);
    selection += base;
    int previous = selection[0];
    uint flag = 0;
    if (pivot < previous + rows && candidate < rows && candidate > pivot - previous) {
        int a = (pivot < previous ? selection[pivot + 2] : (int)(uint)order[start + pivot - previous]) * atoms;
        int b = (int)(uint)order[start + candidate] * atoms;
        float sum = 0.0f;
        for (int k = 0; k < heavy_atoms; ++k) {
            int i = heavy[k];
            float3 d = coords[a + i].xyz - coords[b + i].xyz;
            sum += dot(d, d);
        }
        flag = sum < cutoff - tolerance ? 1u
             : (!isfinite(sum) || sum <= cutoff + tolerance ? 2u : 0u);
    }
    local uint tags[128];
    tags[slot + lane] = flag;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane == 0 && pivot < previous + rows) {
        uint2 masks = (uint2)(0);
        for (int bit = 0; bit < 32; ++bit) {
            uint tag = tags[slot + bit];
            masks.x |= (uint)(tag == 1u) << bit;
            masks.y |= (uint)(tag == 2u) << bit;
        }
        conflicts[pivot * words + get_group_id(0)] = masks;
    }
}

// The ordered decisions are serial. The distance tests above are independent.
// A pivot masks an entire word at once rather than rejecting later rows one by one.
kernel void keep_poses(
    global const uint2 *conflicts, global const ulong *order, global int *selection,
    int rows, int words, int start, int target, int base
) {
    local uint blocked[BLOCKED_WORDS];
    local uint uncertain[BLOCKED_WORDS];
    selection += base;
    int previous = selection[0];
    int chosen = previous;
    for (int word = 0; word < words; ++word) {
        uint mask = 0;
        uint ambiguous = 0;
        for (int pivot = 0; pivot < previous; ++pivot) {
            uint2 bits = conflicts[pivot * words + word];
            mask |= bits.x;
            ambiguous |= bits.y;
        }
        blocked[word] = mask;
        uncertain[word] = ambiguous;
    }

    for (int word = 0; word < words && chosen < target; ++word) {
        while (blocked[word] != 0xffffffffu && chosen < target) {
            uint free = ~blocked[word];
            int bit = 31 - clz(free & (0u - free));
            int position = 32 * word + bit;
            if (position >= rows)
                break;

            uint candidate = 1u << bit;
            // An imprecise distance already ruled out by a known conflict
            // cannot change the ordered decision.
            if (uncertain[word] & candidate) {
                selection[1] = 1;
                return;
            }
            selection[2 + chosen++] = (int)(uint)order[start + position];
            blocked[word] |= candidate;
            for (int update = word; update < words; ++update) {
                uint2 bits = conflicts[(previous + position) * words + update];
                blocked[update] |= bits.x;
                uncertain[update] |= bits.y;
            }
        }
    }
    selection[0] = chosen;
}

#ifdef SHOAL_WARP_REDUCE
// One full 32-lane NVIDIA warp owns each pose. Every lane gets the same sum.
inline float warp_sum(float value) {
    for (int offset = WIDTH / 2; offset > 0; offset >>= 1) {
        uint other;
        asm("shfl.sync.bfly.b32 %0, %1, %2, 31, -1;"
            : "=r"(other) : "r"(as_uint(value)), "r"(offset));
        value += as_float(other);
    }
    return value;
}
#endif

// Relax one candidate pose per workgroup by projecting Cartesian gradients
// onto translation, rotation, and torsions. Return the best state encountered.
// The host derives relax_batch from this signature and the initial pose index.
__attribute__((reqd_work_group_size(WIDTH, 1, 1)))
kernel void relax(
    global const float *initial, global float *states, global float2 *scores,
    global float4 *output_coords, global const float4 *base,
    global const uint *membership, global const int2 *axes,
    global const float4 *unit_axes, global const int *peer_offsets,
    global const int *peers,
#ifdef SHOAL_CHARGES
    global const float *charges,
#endif
    global const float *maps,
    global const float4 *receptor, global const int *tile_offsets,
    global const int *tile_atoms,
#ifdef SHOAL_DKOES_SCORING
    global const float *receptor_charges,
#endif
#ifdef SHOAL_FLEX
#ifdef SHOAL_AD4
    global const uchar *flex_movable,
#else
    global const int *flex_offsets, global const int *flex_neighbors,
#endif
#endif
    float4 origin, float inverse_spacing, int4 dims, int4 tiles, int atoms, int torsions,
#ifdef SHOAL_FLEX
    int ligand_atoms,
#endif
    int iterations,
    float rate, int exact, int pose_offset
) {
    int lane = get_local_id(0), pose = get_group_id(0) + pose_offset;
#ifndef SHOAL_FLEX
    int ligand_atoms = atoms;
#endif
    int stride = 7 + torsions, parameters = 6 + torsions;
    local float p[7 + MAX_TORSIONS], best[7 + MAX_TORSIONS];
    local float update[MAX_PARAMETERS];
    local float2 trig[MAX_TORSIONS];
    local float4 positions[MAX_ATOMS], gradients[MAX_ATOMS];
#ifndef SHOAL_WARP_REDUCE
    local float2 partial[WIDTH];
    local int improved;
#endif
    float2 best_value = (float2)(INFINITY);
#if MAX_PARAMETERS > 2 * WIDTH
    float4 first = (float4)(0), second = (float4)(0);
#else
    float2 first = (float2)(0), second = (float2)(0);
#endif
    for (int j = lane; j < stride; j += WIDTH) p[j] = initial[pose * stride + j];

    for (int step = 0; step <= iterations; ++step) {
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int j = lane; j < torsions; j += WIDTH) {
            float cosine;
            float sine = sincos(p[7 + j], &cosine);
            trig[j] = (float2)(cosine, sine);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int i = lane; i < atoms; i += WIDTH) {
            float3 point = transform_atom(i, base, membership, axes, unit_axes, trig, p
#ifdef SHOAL_FLEX
                                          , ligand_atoms
#endif
#if MAX_TORSIONS > WIDTH
                                          , atoms, torsions
#endif
            );
            positions[i] = (float4)(point, base[i].w);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        float2 energy = (float2)(0);
        for (int i = lane; i < atoms; i += WIDTH) {
            float4 point = positions[i];
            int type = (int)point.w;
            float4 grad = (float4)(0);
            if (type >= 0) {
#ifdef SHOAL_FLEX
                if (i >= ligand_atoms) {
#ifdef SHOAL_AD4
                    if (flex_movable[i - ligand_atoms])
                        grad = ad4_map_gradient(point.xyz, type, charges[i], maps, dims,
                                                origin, inverse_spacing, exact);
#else
                    grad = sidechain_gradient(point.xyz, type, i - ligand_atoms, receptor,
                                              flex_offsets, flex_neighbors
#ifdef SHOAL_DKOES_SCORING
                                              , charges[i], receptor_charges
#endif
                    );
#endif
                    energy.y += grad.w;
                } else {
#endif
#ifdef SHOAL_AD4
                grad = ad4_map_gradient(point.xyz, type, charges[i], maps, dims,
                                        origin, inverse_spacing, exact);
#else
                if (exact)
                    grad = receptor_gradient(point.xyz, type, receptor, tile_offsets, tile_atoms,
                                             origin, inverse_spacing, dims, tiles
#ifdef SHOAL_DKOES_SCORING
                                             , charges[i], receptor_charges
#endif
                    );
                else
                    grad = map_gradient(point.xyz, type, maps, dims, origin, inverse_spacing
#ifdef SHOAL_DKOES_SCORING
                                        , charges[i]
#endif
                    );
#endif
                energy.x += grad.w;
#ifdef SHOAL_FLEX
                }
#endif
                float intra = 0.0f;
                for (int k = peer_offsets[i]; k < peer_offsets[i + 1]; ++k) {
                    int peer = peers[k];
                    float4 other = positions[peer];
                    float3 delta = point.xyz - other.xyz;
                    float r2 = dot(delta, delta);
                    if (r2 < INTRA_CUTOFF2) {
                        float r = sqrt(fmax(r2, 1e-12f));
#ifdef SHOAL_AD4
                        float2 value = ad4_contact(r, type, (int)other.w, charges[i], charges[peer]);
#else
                        float2 value = contact(r, type, (int)other.w);
#ifdef SHOAL_DKOES_SCORING
                        value += dkoes_solvation(r, type, (int)other.w, charges[i], charges[peer]);
#endif
#endif
#ifdef SHOAL_FLEX
                        if ((i < ligand_atoms) != (peer < ligand_atoms))
                            energy.x += 0.5f * value.x;
                        else
#endif
                            intra += value.x;
                        grad.xyz += delta * (value.y / r);
                    }
                }
                energy.y += 0.5f * intra;
            }
            gradients[i] = grad;
        }
#ifdef SHOAL_WARP_REDUCE
        float2 value = (float2)(warp_sum(energy.x), warp_sum(energy.y));
        int improved = value.x + value.y < best_value.x + best_value.y;
        if (improved) best_value = value;
#else
        partial[lane] = energy;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lane == 0) {
            float2 value = (float2)(0);
            for (int i = 0; i < WIDTH; ++i) value += partial[i];
            improved = value.x + value.y < best_value.x + best_value.y;
            if (improved) best_value = value;
        }
#endif
        barrier(CLK_LOCAL_MEM_FENCE);
        if (improved) {
            for (int j = lane; j < stride; j += WIDTH) best[j] = p[j];
        }
        if (step == iterations) break;

        float3 translation = vload3(0, p);
        float decay = (float)(iterations - step) / iterations;
        float scale = rate * (0.035f + 0.965f * decay * decay);
        // One lane per DoF projects the Cartesian energy gradients onto the
        // translation, world-frame rotation and current rotatable bond axes.
        for (int j = lane; j < parameters; j += WIDTH) {
            float grad = 0.0f;
            if (j < 3) {
                for (int i = 0; i < ligand_atoms; ++i) grad += gradients[i][j];
            } else if (j < 6) {
                for (int i = 0; i < ligand_atoms; ++i) {
                    float3 torque = cross(positions[i].xyz - translation, gradients[i].xyz);
                    grad += torque[j - 3];
                }
            } else {
                int bond = j - 6;
                int2 ends = axes[bond];
                float3 pivot = positions[ends.x].xyz;
                float3 axis = normalize(positions[ends.y].xyz - pivot);
                uint mask = 1u << (bond % 32);
                global const uint *affected = membership + (bond / 32) * atoms;
                for (int i = 0; i < atoms; ++i) {
                    if (affected[i] & mask)
                        grad += dot(axis, cross(positions[i].xyz - pivot, gradients[i].xyz));
                }
            }
            int slot = j / WIDTH;
            first[slot] = 0.85f * first[slot] + 0.15f * grad;
            second[slot] = 0.98f * second[slot] + 0.02f * grad * grad;
            float weight = j < 3 ? 1.0f : 0.52f;
            update[j] = -scale * weight * first[slot] / (sqrt(second[slot]) + 1e-5f);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lane < 3) {
            p[lane] += update[lane];
        } else if (lane == 3) {
            float4 q = rotation_step(vload4(0, p + 3), vload3(0, update + 3));
            vstore4(q, 0, p + 3);
        }
        for (int j = lane; j < torsions; j += WIDTH) p[7 + j] += update[6 + j];
    }

    for (int j = lane; j < stride; j += WIDTH) states[pose * stride + j] = best[j];
    if (lane == 0) scores[pose] = best_value;
    if (output_coords == 0) return;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int j = lane; j < torsions; j += WIDTH) {
        float cosine;
        float sine = sincos(best[7 + j], &cosine);
        trig[j] = (float2)(cosine, sine);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int i = lane; i < atoms; i += WIDTH) {
        float3 point = transform_atom(i, base, membership, axes, unit_axes, trig, best
#ifdef SHOAL_FLEX
                                      , ligand_atoms
#endif
#if MAX_TORSIONS > WIDTH
                                      , atoms, torsions
#endif
        );
        output_coords[pose * atoms + i] = (float4)(point, 0);
    }
}
