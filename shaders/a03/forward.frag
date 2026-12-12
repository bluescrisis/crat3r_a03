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
layout(location = 1) in vec3 fragNormal;   // 3.1
layout(location = 2) in vec3 fragWorldPos; // 3.1
layout(location = 3) in vec4 fragLightSpacePos; //3.4

layout(location = 0) out vec4 outColor;

layout(binding = 0) uniform sampler2D texSampler;

struct PointLight {
    vec3 pos;
    float radius;
    vec3 col;
    float intensity;
};

layout(binding = 1) uniform UniformBuffer {
  vec4 baseColor;
  uint hasTexture;
  float metallic;   // 3.3
  float roughness;  // 3.3
} ubo;

layout(set = 1, binding = 1) uniform FrameUniformBuffer {
    vec3 camPos;
    vec3 sunDir;
    vec3 sunCol;
    float sunIntensity;
    float ambientIntensity;
    PointLight pointLights[8];
    uint numLights;
} frame;

layout(set = 1, binding = 2) uniform sampler2D shadowSampler;

const float PI = 3.14159265358979323846264338327950288;
const float INV_PI = 0.31831015504887652430775499030746;

// Trowbridge-Reitz GGX normal distribution
float DistributionGGX(vec3 N, vec3 H, float roughness) {
    float a = roughness * roughness;
    float a2 = a * a;
    float NdotH = max(dot(N, H), 0.0);
    float NdotH2 = NdotH * NdotH;

    float nom   = a2;
    float denom = (NdotH2 * (a2 - 1.0) + 1.0);
    denom = PI * denom * denom;

    return nom / max(denom, 0.0001); // nicht durch 0 teilen
}

// Smith’s method with Schlick-GGX
float GeometrySchlickGGX(float NdotV, float roughness) {
    float r = (roughness + 1.0);
    float k = (r * r) / 8.0; // fuer direct lighting

    float nom   = NdotV;
    float denom = NdotV * (1.0 - k) + k;

    return nom / max(denom, 0.0001);
}

float GeometrySmith(vec3 N, vec3 V, vec3 L, float roughness) {
    float NdotV = max(dot(N, V), 0.0);
    float NdotL = max(dot(N, L), 0.0);
    float ggx2 = GeometrySchlickGGX(NdotV, roughness);
    float ggx1 = GeometrySchlickGGX(NdotL, roughness);

    return ggx1 * ggx2;
}

// Fresnel (Schlick's approximation)
vec3 fresnelSchlick(float cosTheta, vec3 F0) {
    return F0 + (1.0 - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

vec3 evaluateBRDF(vec3 N, vec3 V, vec3 L, vec3 radiance, vec3 albedo, float metallic, float roughness) {
    vec3 H = normalize(L + V); // half vector für Blinn

    // Cook-Torrance BRDF 
    float NDF = DistributionGGX(N, H, roughness);
    float G   = GeometrySmith(N, V, L, roughness);
    vec3  F   = fresnelSchlick(max(dot(H, V), 0.0), mix(vec3(0.04), albedo.rgb, metallic));

    vec3 numerator    = NDF * G * F;
    float denominator = 4.0 * max(dot(N, V), 0.0) * max(dot(N, L), 0.0) + 0.0001;
    vec3 specular     = numerator / denominator;

    // Diffuse und Specular weighten
    vec3 kS = F;
    vec3 kD = (vec3(1.0) - kS) * (1.0 - metallic); // metal hat kein diffuse

    // Radiance
    float NdotL = max(dot(N, L), 0.0);
    return (kD * albedo * INV_PI + specular) * radiance * NdotL;
}

float calculateShadow(vec3 N, vec3 L, vec3 projCoords) {
    // ausserhalb von shadow map
    if (projCoords.z > 1.0 ||
        projCoords.x < 0.0 || projCoords.x > 1.0 ||
        projCoords.y < 0.0 || projCoords.y > 1.0) {
        return 0.0;
    }

    const vec2 texelSize = 1.0 / vec2(textureSize(shadowSampler, 0));
    float bias = max(0.02 * (1.0 - dot(N, L)), 0.001);
    float currentDepth = projCoords.z;

    float shadow = 0.0;
    // 3x3 Kernel
    for (int x = -1; x <= 1; x++) {
        for (int y = -1; y <= 1; y++) {
            float pcfDepth = texture(shadowSampler,
                projCoords.xy + vec2(x, y) * texelSize).r;
            shadow += (currentDepth - bias > pcfDepth) ? 1.0 : 0.0;
        }
    }
    shadow /= 9.0;

    return shadow;
}

void main() {
    // outColor = (ubo.hasTexture != 0) ? texture(texSampler, fragUv) : ubo.baseColor;
    //outColor = vec4(normalize(fragNormal), 1.0);  // 3.1
    //outColor = vec4(normalize(fragWorldPos), 1.0);  // 3.1
    vec4 albedo = (ubo.hasTexture != 0) ? texture(texSampler, fragUv) : ubo.baseColor;

    float metallic = ubo.metallic;
    float roughness = clamp(ubo.roughness, 0.05, 1.0); //damit nicht durch 0 teilbar

    vec3 N = normalize(fragNormal);
    vec3 L = normalize(-frame.sunDir); // Richtung zur Sonne
    vec3 V = normalize(frame.camPos - fragWorldPos); // Richtung zur Kamera
    
    // sunIntensity, um Licht zu scalen
    vec3 lightColor = frame.sunCol * frame.sunIntensity;

    // 3.6: Point Lights
    vec3 pointLightResult = vec3(0.0);

    for (uint i = 0u; i < frame.numLights; i++) {
        vec3 lightPos = frame.pointLights[i].pos;
        vec3 toLight = lightPos - fragWorldPos;
        float distance = length(toLight);
        
        // Lichtradius prüfen (frühzeitiger Ausstieg)
        if (distance > frame.pointLights[i].radius) {
            continue;
        }
        
        vec3 L_point = toLight / distance; // normalisierter Richtungsvektor
        
        // Quadratischer Falloff mit Radius-Begrenzung (UE4-Formel)
        float d_over_r = distance / frame.pointLights[i].radius;
        float falloff = 1.0 / (distance * distance + 1.0);
        falloff *= max(1.0 - pow(d_over_r, 4.0), 0.0);
        falloff *= falloff; // Quadrieren
        
        // Radiance des Punktlichts (Farbe * Intensität * Falloff)
        vec3 radiance = frame.pointLights[i].col * frame.pointLights[i].intensity * falloff;
        
        // BRDF auswerten und addieren
        pointLightResult += evaluateBRDF(N, V, L_point, radiance, albedo.rgb, metallic, roughness);
    }

    //3.5
    vec3 projCoords = fragLightSpacePos.xyz / fragLightSpacePos.w;
    projCoords.xy = projCoords.xy * 0.5 + 0.5;

    float shadow = calculateShadow(N, L, projCoords);

    vec3 Lo = evaluateBRDF(N, V, L, lightColor, albedo.rgb, metallic, roughness);

    vec3 ambient = frame.ambientIntensity * albedo.rgb;

    vec3 result = ambient + (1.0 - shadow) * Lo + pointLightResult;

    outColor = vec4(result, albedo.a);
}
