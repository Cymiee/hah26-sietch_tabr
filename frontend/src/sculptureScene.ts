import {
  ACESFilmicToneMapping, AmbientLight, BufferAttribute, BufferGeometry, Color, DirectionalLight,
  Mesh, MeshStandardMaterial, PerspectiveCamera, PMREMGenerator, Scene, SRGBColorSpace,
  WebGLRenderer,
} from 'three'
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js'
import { analysisSize } from './audioAnalysis'
import { palette } from './palette'

const ribbons = 23
const segments = 160
const signalSize = 32
const length = 13.2

function bell(x: number, center: number, width: number) {
  return Math.exp(-Math.pow((x - center) / width, 2))
}

function profile(x: number) {
  const height = 0.91 + 0.33 * bell(x, 0.7, 2.8) + 0.22 * bell(x, -5.1, 1.5)
  const phase = 2.45 * x + 0.32 * Math.sin(x * 0.77) + 0.36
  return height * Math.sin(phase) + 0.22 * Math.sin(x * 3.58 - 0.55) + 0.16 * Math.cos(x * 0.79)
}

function carveRibbons() {
  const positions: number[] = []
  const coordinates: number[] = []
  const lanes: number[] = []
  const colors: number[] = []
  const indices: number[] = []
  const crossSection = [
    [-0.043, -0.007], [-0.038, -0.013], [0.038, -0.013], [0.043, -0.007],
    [0.043, 0.007], [0.038, 0.013], [-0.038, 0.013], [-0.043, 0.007],
  ]
  const sides = crossSection.length
  const edgeTint = new Color(palette.accent)
  const faceTint = new Color(palette.forest)
  const tint = new Color()
  for (let ribbon = 0; ribbon < ribbons; ribbon++) {
    const lane = 2 * ribbon / (ribbons - 1) - 1
    const base = positions.length / 3
    for (let point = 0; point <= segments; point++) {
      const along = point / segments
      const x = (along - 0.5) * length
      const crest = profile(x - lane * 0.52)
      const curl = 0.06 + 0.66 * Math.sin(x * 0.87 - 0.45) + 0.26 * Math.cos(x * 1.72) + lane * 0.16
      const spread = 1.24 + 0.23 * Math.cos(x * 0.71) + 0.21 * bell(x, 0.9, 2.8)
      const y = crest + lane * spread * Math.sin(curl) + 0.10 * (1 - lane * lane)
      const z = lane * spread * Math.cos(curl) + 0.23 * Math.sin(x * 0.55)
      for (let side = 0; side < sides; side++) {
        const [u, v] = crossSection[side]
        const taper = 0.87 + 0.13 * Math.cos(lane * Math.PI * 0.6)
        positions.push(
          x + lane * 0.21 + v * 0.5,
          y + taper * (u * Math.sin(curl) + v * Math.cos(curl)),
          z + taper * (u * Math.cos(curl) - v * Math.sin(curl)),
        )
        coordinates.push(along, side / sides)
        lanes.push(lane)
        const edge = side === 0 || side === 3 || side === 4 || side === 7
        tint.copy(edge ? edgeTint : faceTint).multiplyScalar(0.9 + 0.19 * (1 - Math.abs(lane)))
        colors.push(tint.r, tint.g, tint.b)
        if (point === segments) continue
        const first = base + point * sides + side
        const next = base + point * sides + (side + 1) % sides
        indices.push(first, first + sides, next, next, first + sides, next + sides)
      }
    }
  }
  const geometry = new BufferGeometry()
  geometry.setAttribute('position', new BufferAttribute(new Float32Array(positions), 3))
  geometry.setAttribute('uv', new BufferAttribute(new Float32Array(coordinates), 2))
  geometry.setAttribute('ribbonLane', new BufferAttribute(new Float32Array(lanes), 1))
  geometry.setAttribute('color', new BufferAttribute(new Float32Array(colors), 3))
  geometry.setIndex(indices)
  geometry.computeVertexNormals()
  return geometry
}

export function createSculpture(host: HTMLDivElement) {
  let renderer: WebGLRenderer
  try {
    renderer = new WebGLRenderer({ alpha: true, antialias: true, powerPreference: 'high-performance' })
  } catch {
    return undefined
  }
  renderer.setClearColor(palette.ink, 0)
  renderer.setPixelRatio(Math.min(1.6, window.devicePixelRatio))
  renderer.outputColorSpace = SRGBColorSpace
  renderer.toneMapping = ACESFilmicToneMapping
  renderer.toneMappingExposure = 0.94
  host.append(renderer.domElement)

  const scene = new Scene()
  const camera = new PerspectiveCamera(27, 1, 0.1, 100)
  const pmrem = new PMREMGenerator(renderer)
  const room = new RoomEnvironment()
  const reflections = pmrem.fromScene(room, 0.045)
  scene.environment = reflections.texture
  scene.environmentIntensity = 0.58
  room.dispose()
  pmrem.dispose()

  const key = new DirectionalLight(palette.accent, 3.0)
  key.position.set(0.9, 5.8, 4.9)
  const rim = new DirectionalLight(palette.forest, 4.4)
  rim.position.set(1.2, 1.5, -6.6)
  const fill = new DirectionalLight(palette.accent, 0.72)
  fill.position.set(-7, 1, 2.7)
  scene.add(key, rim, fill, new AmbientLight(palette.accent, 0.29))

  const geometry = carveRibbons()
  const signal = new Float32Array(signalSize)
  const power = { value: 0 }
  const idlePhase = { value: -1 }
  const material = new MeshStandardMaterial({
    color: palette.accent, metalness: 0.82, roughness: 0.34, vertexColors: true, envMapIntensity: 1.05,
  })
  material.onBeforeCompile = (shader) => {
    shader.uniforms.relaySignal = { value: signal }
    shader.uniforms.relayPower = power
    shader.uniforms.relayIdlePhase = idlePhase
    shader.uniforms.inkColor = { value: new Color(palette.ink).convertLinearToSRGB() }
    shader.uniforms.forestColor = { value: new Color(palette.forest).convertLinearToSRGB() }
    shader.uniforms.accentColor = { value: new Color(palette.accent).convertLinearToSRGB() }
    shader.vertexShader = shader.vertexShader.replace('#include <common>', `#include <common>
      uniform float relaySignal[${signalSize}];
      uniform float relayPower;
      uniform float relayIdlePhase;
      attribute float ribbonLane;
      varying vec2 relayBrush;
      float waveLift() {
        return mix(0.16, 1.16, pow(relayPower, 0.72));
      }
      float voiceAt(float along) {
        float routed = clamp(along + ribbonLane * 0.037, 0.0, 1.0) * ${signalSize - 1}.0;
        int first = int(floor(routed));
        int next = min(first + 1, ${signalSize - 1});
        float taper = sin(clamp(along, 0.0, 1.0) * 3.14159);
        float audio = mix(relaySignal[first], relaySignal[next], smoothstep(0.0, 1.0, fract(routed)));
        float drift = sin(along * 12.0 - relayIdlePhase + ribbonLane * 0.38);
        float breath = cos(along * 6.0 + relayIdlePhase) * 0.014;
        return (audio + (drift * 0.034 + breath) * step(0.0, relayIdlePhase)) * taper;
      }`)
    shader.vertexShader = shader.vertexShader.replace('#include <beginnormal_vertex>', `#include <beginnormal_vertex>
      float localRise = (voiceAt(uv.x + 0.011) - voiceAt(uv.x - 0.011)) * 4.7;
      objectNormal.y /= waveLift();
      objectNormal.x -= objectNormal.y * localRise;`)
    shader.vertexShader = shader.vertexShader.replace('#include <begin_vertex>', `#include <begin_vertex>
      relayBrush = vec2(uv.x, uv.y + ribbonLane * 2.0);
      float sway = voiceAt(uv.x);
      transformed.y = transformed.y * waveLift() + sway * (1.26 + 0.27 * ribbonLane);
      transformed.z *= 1.0 + relayPower * 0.28;
      transformed.z += sway * 0.14 * ribbonLane;
      transformed.x += 0.10 * sway;`)
    shader.fragmentShader = shader.fragmentShader.replace('#include <common>', `#include <common>
      uniform vec3 inkColor;
      uniform vec3 forestColor;
      uniform vec3 accentColor;
      varying vec2 relayBrush;`)
    shader.fragmentShader = shader.fragmentShader.replace('#include <color_fragment>', `#include <color_fragment>
      float fineGrain = sin(relayBrush.y * 103.0 + sin(relayBrush.x * 27.0) * 0.65);
      diffuseColor.rgb *= 0.961 + fineGrain * 0.039;`)
    shader.fragmentShader = shader.fragmentShader.replace('#include <colorspace_fragment>', `#include <colorspace_fragment>
      float lightness = dot(gl_FragColor.rgb, vec3(0.2126, 0.7152, 0.0722));
      float grain = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715)))) - 0.5;
      float tone = lightness + grain * 0.11;
      gl_FragColor.rgb = tone >= 0.30 ? accentColor : tone >= 0.045 ? forestColor : inkColor;`)
  }

  const sculpture = new Mesh(geometry, material)
  sculpture.position.y = -0.14
  sculpture.rotation.set(0.015, -0.08, 0.012)
  scene.add(sculpture)
  const timeSamples = new Float32Array(analysisSize)
  const bins = new Uint8Array(analysisSize / 2)
  const samplesPerPoint = analysisSize / signalSize
  let cursor = 0
  let phase = 0
  const history = new Float32Array(18)

  function present() {
    renderer.render(scene, camera)
  }

  function resize() {
    const { clientWidth: width, clientHeight: height } = host
    if (!width || !height) return
    camera.aspect = width / height
    const distance = Math.min(26, Math.max(9.5, 24.5 / camera.aspect))
    camera.position.set(0, distance * 0.16, distance)
    camera.lookAt(0, -0.01, 0)
    camera.updateProjectionMatrix()
    renderer.setSize(width, height)
    present()
  }
  const observer = new ResizeObserver(resize)
  observer.observe(host)
  resize()

  function render(now: number, analyser?: AnalyserNode, inputLevel = 0) {
    idlePhase.value = (now * 0.00048) % (Math.PI * 2)
    if (analyser) {
      analyser.getFloatTimeDomainData(timeSamples)
      analyser.getByteFrequencyData(bins)
      let sum = 0
      for (const sample of timeSamples) sum += sample * sample
      const rms = Math.sqrt(sum / timeSamples.length)
      const targetPower = Math.min(1, Math.pow(Math.max(0, rms - 0.006) * 11, 0.65))
      const response = targetPower > power.value ? 0.61 : 0.22
      power.value += (targetPower - power.value) * response
      history[cursor] = targetPower
      cursor = (cursor + 1) % history.length
      phase = (phase + 0.22) % (Math.PI * 2)

      for (let i = 0; i < signalSize; i++) {
        const start = i * samplesPerPoint
        let signed = 0
        for (let offset = 0; offset < samplesPerPoint; offset++) signed += timeSamples[start + offset]
        signed /= samplesPerPoint
        const bin = 1 + Math.round((i / (signalSize - 1)) ** 1.8 * 36)
        const body = Math.max(0, (bins[bin] - 58) / 197)
        const trailing = history[(cursor + Math.floor(i / signalSize * history.length)) % history.length]
        const rings = Math.sin(i * 0.48 + phase)
        const target = Math.tanh(signed * 4.1) * 0.62 + rings * body * trailing * 0.72
        signal[i] += (target - signal[i]) * 0.43
      }
    } else {
      const targetPower = Math.min(1, Math.pow(Math.max(0, inputLevel - 0.006) * 11, 0.65))
      power.value += (targetPower - power.value) * (targetPower > power.value ? 0.61 : 0.22)
      for (let i = 0; i < signalSize; i++) signal[i] *= 0.69
    }
    present()
  }

  return {
    canvas: renderer.domElement,
    render,
    reset() {
      power.value = 0
      idlePhase.value = -1
      signal.fill(0)
      history.fill(0)
      present()
    },
    dispose() {
      observer.disconnect()
      geometry.dispose()
      material.dispose()
      reflections.dispose()
      renderer.dispose()
      renderer.domElement.remove()
    },
  }
}
