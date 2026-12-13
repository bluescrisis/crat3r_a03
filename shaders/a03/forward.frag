#version 450

// TODO: Assignment 3.1
// Add inputs for the fragment normal and position.
// You can write these to the output color for debugging.
// Remember to normalize the normals!

// TODO: Assignment 3.2
// First, add the frame uniform buffer at binding 1 of set 1. Then, perform simple Blinn-Phong lighting using
// the new parameters. Calculate the ambient, diffuse, and specular terms and apply them to the output color.
// As we are not performing physically accurate shading yet, you may ignore the sun's intensity for now.
// Use some large value (e.g. 100) for the specular exponent.

// TODO: Assignment 3.3
// Add the metallic and roughness material parameters and implement the Cook-Torrance BRDF. Remember that we
// only have a single infinetely far away directional light source with a constant intensity and color for now.

// TODO: Assignment 3.4
// First, add the shadow sampler. You can display the contents of the shadow map with this very dirty trick:
// outColor = vec4(vec3(texture(shadowSampler, gl_FragCoord.xy / vec2(1920, 1080)).r), 1.0);
//
// Next, add an input for the light-space fragment position. Then, to determine whether the fragment is in shadow,
// first, perform the perspective divide on the light-space fragment position. The resulting xy-position is the
// shadow map coordinate in the range [-1,1]. The z-coordinate is the distance from the fragment to the light.
// Look up the depth in the shadow map and compare the depth values to determine if the fragment is in shadow.
// If so, set the diffuse and specular terms to zero. You may now notice severe shadow acne. Add a small depth
// bias to counteract this phenomenon.

// TODO: Assignment 3.5
// Now, implement percentage-closer filtering for the shadow evaluation. Instead of sampling the shadow map at
// a single location, which creates hard shadows, sample it at multiple locations. Iterate through a small
// kernel (e.g. 3x3) and apply a small offset before sampling the shadow map. Hint: you may use 'textureSize'
// to obtain the size of a texture.

// TODO: Assignment 3.6
// For point lights, first declare a light struct and add the array of point lights to the uniform buffer.

layout(location = 0) in vec2 fragUv;
layout(location = 1) in vec3 fragNormal;
layout(location = 2) in vec3 fragWorldPos;

layout(location = 0) out vec4 outColor;

layout(binding = 0) uniform sampler2D texSampler;
layout(location = 3) in vec4 fragLightSpacePos;
layout(set = 1, binding = 2) uniform sampler2D shadowSampler;

struct PointLight {
    vec3  pos;
    float radius;
    vec3  col;
    float intensity;
};

layout(binding = 1) uniform UniformBuffer {
  vec4  baseColor;
  uint  hasTexture;
  float metallic;
  float roughness;
} ubo;
layout(set = 1, binding = 1) uniform FrameFragmentBuffer {
  vec4  cameraPos;
  vec4  sunDir;
  vec4  sunCol;
  float sunIntensity;
  float ambientIntensity;
  int   numLights;
  int   _pad0;
  PointLight lights[8];
} frame;

const float PI = 3.14159265358979323846264338327950288;
const float INV_PI = 0.31831015504887652430775499030746;
const float SPECULAR_EXPONENT = 100.0;

float DistributionGGX(vec3 N, vec3 H, float roughness) {
  float a  = roughness * roughness;
  float a2 = a * a;
  float NdotH  = max(dot(N, H), 0.0);
  float NdotH2 = NdotH * NdotH;

  float nom   = a2;
  float denom = NdotH2 * (a2 - 1.0) + 1.0;
  denom = PI * denom * denom;

  return nom / max(denom, 1e-4);
}

float GeometrySchlickGGX(float NdotX, float roughness) {
  float r = roughness + 1.0;
  float k = (r * r) / 8.0;
  float nom   = NdotX;
  float denom = NdotX * (1.0 - k) + k;
  return nom / max(denom, 1e-4);
}

float GeometrySmith(vec3 N, vec3 V, vec3 L, float roughness) {
  float NdotV = max(dot(N, V), 0.0);
  float NdotL = max(dot(N, L), 0.0);
  return GeometrySchlickGGX(NdotV, roughness) * GeometrySchlickGGX(NdotL, roughness);
}

vec3 fresnelSchlick(float cosTheta, vec3 F0) {
  return F0 + (1.0 - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}
vec3 evaluatePointLight(PointLight light, vec3 N, vec3 V, vec3 worldPos,
                        vec3 albedo, float metallic, float roughness, vec3 F0) {
    vec3  toLight = light.pos - worldPos;
    float d       = length(toLight);
    if (d > light.radius) return vec3(0.0);

    vec3 L = toLight / d;
    float NdotL = max(dot(N, L), 0.0);
    if (NdotL <= 0.0) return vec3(0.0);

    vec3 H = normalize(L + V);

    float NDF = DistributionGGX(N, H, roughness);
    float G   = GeometrySmith(N, V, L, roughness);
    vec3  F   = fresnelSchlick(max(dot(H, V), 0.0), F0);

    vec3  numerator   = NDF * G * F;
    float denominator = 4.0 * max(dot(N, V), 0.0) * NdotL + 1e-4;
    vec3  specular    = numerator / denominator;

    vec3 kS = F;
    vec3 kD = (vec3(1.0) - kS) * (1.0 - metallic);
    float r2= light.radius * light.radius;
    float d2 = d * d;
    float ratio2 = d2 / r2;
    float window = clamp(1.0 - ratio2 * ratio2, 0.0, 1.0);
    window *= window;
    float falloff = (2.0 / (d2 + 1.0)) * window;

    vec3 radiance = light.col * light.intensity * falloff;

    return (kD * albedo * INV_PI + specular) * radiance * NdotL;
}

const uint TILE_SIZE_LOCAL       = 16u;
const uint TILE_COUNT_X_LOCAL    = 120u;
const uint TILE_COUNT_Y_LOCAL    = 68u;
const uint NUM_TILES_LOCAL       = TILE_COUNT_X_LOCAL * TILE_COUNT_Y_LOCAL;
const uint MAX_LIGHTS_PER_TILE_LOCAL = 8u;

layout(std430, set = 1, binding = 3) readonly buffer TileLightData {
    uint data[];   // [NUM_TILES] counts, then [NUM_TILES * 8] indices
} tileData;

void main() {
  vec4 albedo = (ubo.hasTexture != 0)
        ? texture(texSampler, fragUv)
        : ubo.baseColor;

  vec3 N = normalize(fragNormal);
  vec3 L = normalize(-frame.sunDir.xyz);
  vec3 V = normalize(frame.cameraPos.xyz - fragWorldPos);
  vec3 H = normalize(L + V);

  float metallic  = ubo.metallic;
  float roughness = clamp(ubo.roughness, 0.05, 1.0);

  vec3 F0 = mix(vec3(0.04), albedo.rgb, metallic);

  float NDF = DistributionGGX(N, H, roughness);
  float G = GeometrySmith(N, V, L, roughness);
  vec3  F= fresnelSchlick(max(dot(H, V), 0.0), F0);
  vec3 numerator= NDF * G * F;
  float denominator = 4.0 * max(dot(N, V), 0.0) * max(dot(N, L), 0.0) + 1e-4;
  vec3 specular = numerator / denominator;

  vec3 kS = F;
  vec3 kD = (vec3(1.0) - kS) * (1.0 - metallic);
  float NdotL = max(dot(N, L), 0.0);

  vec3 projCoords = fragLightSpacePos.xyz / fragLightSpacePos.w;
  projCoords.x = projCoords.x * 0.5 + 0.5;
  projCoords.y = projCoords.y * 0.5 + 0.5;

  float currentDepth  = projCoords.z;
  float bias = 0.005;
  //float bias = max(0.01 * (1.0 - dot(N, L)), 0.001);
  vec2 texelSize = 1.0 / vec2(textureSize(shadowSampler, 0));
  float shadow = 0.0;

  for (int x = -1; x <= 1; ++x) {
    for (int y = -1; y <= 1; ++y) {
        vec2 offset = vec2(x, y) * texelSize;
        float closestDepth = texture(shadowSampler, projCoords.xy + offset).r;
        shadow += (currentDepth - bias > closestDepth) ? 0.0 : 1.0;
    }
  }
  shadow /= 9.0;

  vec3 sunRadiance = frame.sunCol.xyz * frame.sunIntensity;
    vec3 Lo = (kD * albedo.rgb * INV_PI + specular) * sunRadiance * NdotL * shadow;
    vec3 pointLo = vec3(0.0);
    uint tileX = uint(gl_FragCoord.x) / TILE_SIZE_LOCAL;
    uint tileY = uint(gl_FragCoord.y) / TILE_SIZE_LOCAL;
    uint tileIdx = tileY * TILE_COUNT_X_LOCAL + tileX;
    uint lightCount = tileData.data[tileIdx];
    uint baseIdx    = NUM_TILES_LOCAL + tileIdx * MAX_LIGHTS_PER_TILE_LOCAL;
    for (uint j = 0u; j < lightCount; ++j) {
        uint lightIdx = tileData.data[baseIdx + j];
        pointLo += evaluatePointLight(frame.lights[lightIdx], N, V, fragWorldPos,
                                      albedo.rgb, metallic, roughness, F0);
    }
    vec3 ambient = frame.ambientIntensity * albedo.rgb;
    outColor = vec4(ambient + Lo + pointLo, albedo.a);

}
