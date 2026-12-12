#version 450

// TODO: Assignment 3.1
// First, add an input for the vertex normals and pass them to the fragment shader.
//
// Later on, add a uniform buffer at binding zero of set one that contains the view-projection matrix.
// Update the push constants, which now hold the model and normal matrices. Then, update the position calculations
// and apply the normal matrix. Additionally, pass the world-space position to the fragment shader.

// TODO: Assignment 3.4
// Add the sun's view projection matrix to the uniform buffer. Then transform the vertex position to light-space
// and pass it to the fragment shader. Remember that the perspective divide has to be done in the fragment shader!

layout(location = 0) in vec3 inPos;
layout(location = 1) in vec2 inUv;
layout(location = 2) in vec3 inNormal;        // 3.1

layout(location = 0) out vec2 fragUv;
layout(location = 1) out vec3 fragNormal;      // 3.1
layout(location = 2) out vec3 fragWorldPos;    // 3.1

layout(push_constant) uniform PushConstants {
  mat4 model;
  mat4 normalMat; // 3.1
} pc;

layout(set = 1, binding = 0) uniform FrameUniformBuffer {
  mat4 viewProj;
  mat4 sunViewProj;   //3.4
} frame;

layout(location = 3) out vec4 fragLightSpacePos;   // 3.4

void main() {
  const vec4 worldPos = pc.model * vec4(inPos, 1.0);
  fragWorldPos = worldPos.xyz;
  fragNormal = mat3(pc.normalMat) * inNormal;
  gl_Position = frame.viewProj * worldPos;
  fragUv = inUv;

  // 3.4 vec4, da -> xyz / w im fragment shader
  fragLightSpacePos = frame.sunViewProj * worldPos;
}
