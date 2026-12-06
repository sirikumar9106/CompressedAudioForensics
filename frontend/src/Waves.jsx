import { useEffect, useRef } from "react";

export const waves = { paused: false };

// Nine slowly drifting waveforms, like a live spectrogram trace. Same shapes as before, but drawn by the
// graphics card (WebGL fragment shader) so the main thread is free; falls back to a 2D canvas if WebGL is missing.
const LINES = Array.from({ length: 9 }, (_, i) => [
  0.18 + i * 0.085, 0.025 + (i % 3) * 0.014, 1.4 + (i % 4) * 0.55, 0.06 + (i % 5) * 0.025, i * 1.7, 0.16 + (i % 3) * 0.07,
]); // y, amplitude, waves across, speed, phase, opacity

const FRAG = `precision highp float;
uniform vec2 uRes; uniform float uTime; uniform float uDpr; uniform float uL[54];
float wave(float u, float t, float y, float amp, float k, float s, float ph) {
  float env = 0.55 + 0.45 * sin(u * 6.2832 + t * s * 2.0 + ph);
  return y * uRes.y + uRes.y * amp * env * (sin(u * k * 6.283 + t * s * 6.0 + ph) + 0.35 * sin(u * k * 17.0 - t * s * 9.0));
}
void main() {
  vec2 p = vec2(gl_FragCoord.x, uRes.y - gl_FragCoord.y);
  float u = p.x / uRes.x, du = 1.0 / uRes.x, keep = 1.0;
  for (int i = 0; i < 9; i++) {                                   // array reads use the loop index (portable WebGL 1)
    float y0 = uL[i*6], amp = uL[i*6+1], k = uL[i*6+2], s = uL[i*6+3], ph = uL[i*6+4], a = uL[i*6+5];
    float y = wave(u, uTime, y0, amp, k, s, ph), slope = wave(u + du, uTime, y0, amp, k, s, ph) - y;
    float d = abs(p.y - y) / sqrt(1.0 + slope * slope);           // distance to the curve, in pixels
    float w = (a > 0.25 ? 1.05 : 0.65) * uDpr;                     // half line width
    keep *= 1.0 - a * (1.0 - smoothstep(w - 0.6 * uDpr, w + 0.6 * uDpr, d));
  }
  float alpha = 1.0 - keep;
  gl_FragColor = vec4(vec3(176.0, 132.0, 52.0) / 255.0 * alpha, alpha);   // premultiplied gold
}`;

// Use the shader only on a real graphics card: a software "GPU" would make it slower than the 2D canvas.
// Tested on a spare canvas, because a canvas that has given out a WebGL context can no longer give a 2D one.
function realGPU() {
  const gl = document.createElement("canvas").getContext("webgl");
  if (!gl) return false;
  const info = gl.getExtension("WEBGL_debug_renderer_info");
  return !/swiftshader|llvmpipe|software|basic render/i.test(info ? gl.getParameter(info.UNMASKED_RENDERER_WEBGL) : "");
}

function startGL(c, still) {
  if (!realGPU()) return null;
  const gl = c.getContext("webgl", { premultipliedAlpha: true, antialias: false, powerPreference: "high-performance" });
  if (!gl) return null;
  const sh = (type, src) => { const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); return gl.getShaderParameter(s, gl.COMPILE_STATUS) ? s : null; };
  const vs = sh(gl.VERTEX_SHADER, "attribute vec2 a; void main(){ gl_Position = vec4(a, 0.0, 1.0); }"), fs = sh(gl.FRAGMENT_SHADER, FRAG);
  if (!vs || !fs) return null;
  const pr = gl.createProgram(); gl.attachShader(pr, vs); gl.attachShader(pr, fs); gl.linkProgram(pr);
  if (!gl.getProgramParameter(pr, gl.LINK_STATUS)) return null;
  gl.useProgram(pr);
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
  const loc = gl.getAttribLocation(pr, "a"); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
  const U = (n) => gl.getUniformLocation(pr, n);
  gl.uniform1fv(U("uL"), new Float32Array(LINES.flat()));
  const uRes = U("uRes"), uTime = U("uTime"), uDpr = U("uDpr");
  const size = () => {
    const k = devicePixelRatio || 1;
    c.width = innerWidth * k; c.height = innerHeight * k;
    gl.viewport(0, 0, c.width, c.height); gl.uniform2f(uRes, c.width, c.height); gl.uniform1f(uDpr, k);
  };
  const draw = (ms) => { gl.uniform1f(uTime, ms / 1000); gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4); };
  size();
  let raf;
  const frame = (ms) => { if (!waves.paused || still) draw(ms); if (!still) raf = requestAnimationFrame(frame); };
  const resize = () => { size(); if (still) draw(0); };
  addEventListener("resize", resize); raf = requestAnimationFrame(frame);
  return () => { cancelAnimationFrame(raf); removeEventListener("resize", resize); };
}

function start2D(c, still) {
  const g = c.getContext("2d"); let raf, w, h;
  const size = () => { w = c.width = innerWidth; h = c.height = innerHeight; };
  const frame = (ms) => {
    if (waves.paused && !still) { raf = requestAnimationFrame(frame); return; }
    const t = ms / 1000; g.clearRect(0, 0, w, h);
    for (const [y0, amp, k, s, ph, a] of LINES) {
      g.beginPath();
      for (let x = 0; x <= w + 8; x += 8) {
        const u = x / w, env = 0.55 + 0.45 * Math.sin(u * Math.PI * 2 + t * s * 2 + ph);
        const y = y0 * h + h * amp * env * (Math.sin(u * k * 6.283 + t * s * 6 + ph) + 0.35 * Math.sin(u * k * 17 - t * s * 9));
        x ? g.lineTo(x, y) : g.moveTo(x, y);
      }
      g.strokeStyle = `rgba(176, 132, 52, ${a})`; g.lineWidth = 1.3 + (a > 0.25) * 0.8; g.stroke();
    }
    if (!still) raf = requestAnimationFrame(frame);
  };
  const resize = () => { size(); if (still) frame(0); };
  size(); addEventListener("resize", resize); raf = requestAnimationFrame(frame);
  return () => { cancelAnimationFrame(raf); removeEventListener("resize", resize); };
}

export default function Waves() {
  const ref = useRef();
  useEffect(() => {
    const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
    return startGL(ref.current, still) || start2D(ref.current, still);
  }, []);
  return <canvas ref={ref} className="waves" aria-hidden />;
}
