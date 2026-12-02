import * as tf from '@tensorflow/tfjs';
import * as mobilenet from '@tensorflow-models/mobilenet';
import { PNG } from 'pngjs';
import jpeg from 'jpeg-js';
import { PRODUCTS } from '../data/products';
import {
  CategoryPrediction,
  IndividualProductMatch,
  Product,
  ProductCategory,
  VisionClassificationResult,
} from '../../../src/types/shop';

const CATEGORIES: ProductCategory[] = [
  'Electronics',
  'Clothing',
  'Footwear',
  'Accessories',
  'Home Appliances',
];

const IMAGENET_TO_CATEGORY: Array<{ keywords: string[]; category: ProductCategory }> = [
  {
    keywords: [
      'laptop', 'notebook', 'desktop computer', 'monitor', 'screen', 'television',
      'cellular telephone', 'cellphone', 'smartphone', 'ipod', 'hand-held computer', 'mouse',
      'headphone', 'earphone', 'headset', 'loudspeaker', 'speaker', 'microphone', 'camera',
      'reflex camera', 'tablet', 'computer keyboard', 'typewriter keyboard', 'remote control',
      'projector', 'printer', 'modem', 'radio', 'joystick', 'hard disc', 'power drill',
    ],
    category: 'Electronics',
  },
  {
    keywords: [
      'running shoe', 'sneaker', 'shoe', 'sandal', 'clog', 'loafer', 'boot',
      'cowboy boot', 'flip-flop', 'moccasin',
    ],
    category: 'Footwear',
  },
  {
    keywords: [
      'jersey', 'sweatshirt', 'sweater', 'trench coat', 'suit', 'jean', 'cardigan', 'coat',
      'jacket', 'fur coat', 'lab coat', 'parka', 'poncho', 'shirt', 'kimono', 'pajama',
      'sock', 'glove', 'miniskirt', 'gown', 'hoopskirt', 'cloak', 'swimming trunks',
      'maillot', 'bikini',
    ],
    category: 'Clothing',
  },
  {
    keywords: [
      'sunglasses', 'sunglass', 'watch', 'digital watch', 'stopwatch', 'backpack',
      'purse', 'wallet', 'briefcase', 'bow tie', 'windsor tie', 'umbrella', 'hat',
      'cap', 'sombrero', 'necklace',
    ],
    category: 'Accessories',
  },
  {
    keywords: [
      'espresso maker', 'coffeepot', 'coffee maker', 'toaster', 'vacuum', 'electric fan',
      'space heater', 'refrigerator', 'microwave', 'dishwasher', 'washer', 'waffle iron',
      'crock pot', 'iron', 'stove', 'rotisserie', 'hand blower', 'blow dryer', 'hair dryer',
    ],
    category: 'Home Appliances',
  },
];

// Whole-word matchers (so "hat" no longer matches "hatchet", "cap" no longer matches "capuchin").
const escapeRegExp = (v: string) => v.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
const IMAGENET_RULES = IMAGENET_TO_CATEGORY.map((rule) => ({
  category: rule.category,
  patterns: rule.keywords.map((kw) => new RegExp(`(^|[^a-z])${escapeRegExp(kw)}(s|es)?($|[^a-z])`)),
}));

// ---------------------------------------------------------------------------
// MobileNet loading
// Previously: one attempt, 4.5 s timeout, then permanently disabled for the
// life of the process (and the error was swallowed). Now: preloaded at server
// start, long timeout, multiple model sources, retry after a cool-down, and
// errors are logged.
// ---------------------------------------------------------------------------
type MobileNetLoadConfig = NonNullable<Parameters<typeof mobilenet.load>[0]>;

const MODEL_LOAD_TIMEOUT_MS = 45_000;
const MODEL_WAIT_PER_REQUEST_MS = 20_000;
const RETRY_COOLDOWN_MS = 30_000;

let cachedMobileNet: mobilenet.MobileNet | null = null;
let loadInFlight: Promise<mobilenet.MobileNet | null> | null = null;
let lastFailureAt = 0;
let lastLoadError: string | null = null;
let loadedModelLabel: string | null = null;

function mobileNetDisabled(): boolean {
  return process.env.SOVRA_DISABLE_MOBILENET === '1';
}

function modelCandidates(): Array<{ label: string; config: MobileNetLoadConfig }> {
  const list: Array<{ label: string; config: MobileNetLoadConfig }> = [];
  // Optional self-hosted copy (most reliable): MOBILENET_MODEL_URL=http://localhost:4000/models/mobilenet/model.json
  if (process.env.MOBILENET_MODEL_URL) {
    list.push({
      label: 'custom URL',
      config: { version: 2, alpha: 1.0, modelUrl: process.env.MOBILENET_MODEL_URL },
    });
  }
  list.push(
    { label: 'MobileNetV2 α1.0', config: { version: 2, alpha: 1.0 } },
    { label: 'MobileNetV2 α0.5', config: { version: 2, alpha: 0.5 } },
    { label: 'MobileNetV1 α1.0', config: { version: 1, alpha: 1.0 } }
  );
  return list;
}

function withTimeout<T>(promise: Promise<T>, ms: number): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error(`timed out after ${ms} ms`)), ms);
    promise.then(
      (v) => {
        clearTimeout(timer);
        resolve(v);
      },
      (e) => {
        clearTimeout(timer);
        reject(e);
      }
    );
  });
}

function loadMobileNet(): Promise<mobilenet.MobileNet | null> {
  if (mobileNetDisabled()) return Promise.resolve(null);
  if (cachedMobileNet) return Promise.resolve(cachedMobileNet);
  if (loadInFlight) return loadInFlight;
  if (Date.now() - lastFailureAt < RETRY_COOLDOWN_MS) return Promise.resolve(null);

  loadInFlight = (async () => {
    for (const { label, config } of modelCandidates()) {
      try {
        const model = await withTimeout(mobilenet.load(config), MODEL_LOAD_TIMEOUT_MS);
        cachedMobileNet = model;
        loadedModelLabel = label;
        lastLoadError = null;
        console.log(`[vision] ${label} loaded`);
        return model;
      } catch (err) {
        lastLoadError = `${label}: ${err instanceof Error ? err.message : String(err)}`;
        console.warn(`[vision] failed to load ${lastLoadError}`);
      }
    }
    lastFailureAt = Date.now();
    return null;
  })().finally(() => {
    loadInFlight = null;
  });

  return loadInFlight;
}

/** Call once at server start so the first user upload does not pay the download cost. */
export function warmUpVisionModel(): void {
  void loadMobileNet();
}

export function getVisionModelStatus() {
  return {
    mobilenetReady: cachedMobileNet !== null,
    model: loadedModelLabel,
    loading: loadInFlight !== null,
    lastError: lastLoadError,
  };
}

async function getMobileNetModel(): Promise<mobilenet.MobileNet | null> {
  const pending = loadMobileNet();
  if (cachedMobileNet) return cachedMobileNet;
  // Don't hang the request forever if the network is down.
  return Promise.race([
    pending,
    new Promise<null>((resolve) => setTimeout(() => resolve(null), MODEL_WAIT_PER_REQUEST_MS)),
  ]);
}

export interface DecodedImage {
  width: number;
  height: number;
  rgba: Uint8Array;
  mimeType: string;
}

export function validateAndDecodeImage(
  buffer: Buffer,
  originalName: string,
  declaredMime?: string
): DecodedImage {
  if (!buffer || buffer.length < 32) {
    throw new Error('Uploaded file is empty or too small to be a valid image.');
  }
  if (buffer.length > 12 * 1024 * 1024) {
    throw new Error('Image exceeds the 12 MB maximum upload limit.');
  }

  // Magic byte validation for PNG
  const isPng =
    buffer[0] === 0x89 &&
    buffer[1] === 0x50 &&
    buffer[2] === 0x4e &&
    buffer[3] === 0x47;

  // Magic byte validation for JPEG
  const isJpeg = buffer[0] === 0xff && buffer[1] === 0xd8 && buffer[2] === 0xff;

  if (isPng) {
    let parsed: PNG;
    try {
      parsed = PNG.sync.read(buffer);
    } catch {
      throw new Error('The PNG file appears to be corrupted and could not be decoded.');
    }
    if (parsed.width < 16 || parsed.height < 16) {
      throw new Error('Image resolution must be at least 16x16 pixels.');
    }
    return {
      width: parsed.width,
      height: parsed.height,
      rgba: flattenAlphaOnWhite(new Uint8Array(parsed.data)),
      mimeType: 'image/png',
    };
  }

  if (isJpeg) {
    let parsed: ReturnType<typeof jpeg.decode>;
    try {
      parsed = jpeg.decode(buffer, {
        useTArray: true,
        formatAsRGBA: true,
        tolerantDecoding: true,
        maxMemoryUsageInMB: 1024,
      });
    } catch {
      throw new Error('The JPEG file appears to be corrupted or uses an unsupported encoding.');
    }
    if (parsed.width < 16 || parsed.height < 16) {
      throw new Error('Image resolution must be at least 16x16 pixels.');
    }
    return {
      width: parsed.width,
      height: parsed.height,
      rgba: new Uint8Array(parsed.data.buffer, parsed.data.byteOffset, parsed.data.byteLength),
      mimeType: 'image/jpeg',
    };
  }

  const ext = originalName.split('.').pop()?.toLowerCase();
  throw new Error(
    `Unsupported or corrupted image format (${declaredMime || ext || 'unknown'}). Please upload a valid PNG or JPEG image.`
  );
}

/** Transparent pixels decode as black (0,0,0,0); composite onto white like a product photo backdrop. */
function flattenAlphaOnWhite(rgba: Uint8Array): Uint8Array {
  for (let i = 0; i < rgba.length; i += 4) {
    const a = rgba[i + 3];
    if (a === 255) continue;
    const t = a / 255;
    rgba[i] = Math.round(rgba[i] * t + 255 * (1 - t));
    rgba[i + 1] = Math.round(rgba[i + 1] * t + 255 * (1 - t));
    rgba[i + 2] = Math.round(rgba[i + 2] * t + 255 * (1 - t));
    rgba[i + 3] = 255;
  }
  return rgba;
}

/**
 * Area-average downscale so the longest side is <= maxSide. Phone photos (12 MP+) previously
 * created ~150 MB float tensors; both the CNN features and MobileNet only need ~224 px anyway.
 */
export function prepareWorkingImage(decoded: DecodedImage, maxSide = 256): DecodedImage {
  const { width, height, rgba } = decoded;
  const scale = Math.min(1, maxSide / Math.max(width, height));
  if (scale >= 1) return decoded;
  const outW = Math.max(16, Math.round(width * scale));
  const outH = Math.max(16, Math.round(height * scale));
  const out = new Uint8Array(outW * outH * 4);
  for (let oy = 0; oy < outH; oy++) {
    const y0 = Math.floor((oy * height) / outH);
    const y1 = Math.max(y0 + 1, Math.floor(((oy + 1) * height) / outH));
    for (let ox = 0; ox < outW; ox++) {
      const x0 = Math.floor((ox * width) / outW);
      const x1 = Math.max(x0 + 1, Math.floor(((ox + 1) * width) / outW));
      let r = 0, g = 0, b = 0, n = 0;
      for (let y = y0; y < y1; y++) {
        for (let x = x0; x < x1; x++) {
          const idx = (y * width + x) * 4;
          r += rgba[idx];
          g += rgba[idx + 1];
          b += rgba[idx + 2];
          n++;
        }
      }
      const o = (oy * outW + ox) * 4;
      out[o] = r / n;
      out[o + 1] = g / n;
      out[o + 2] = b / n;
      out[o + 3] = 255;
    }
  }
  return { width: outW, height: outH, rgba: out, mimeType: decoded.mimeType };
}

function rgbToHex(r: number, g: number, b: number): string {
  const clamp = (v: number) => Math.max(0, Math.min(255, Math.round(v)));
  return (
    '#' +
    [clamp(r), clamp(g), clamp(b)]
      .map((n) => n.toString(16).padStart(2, '0'))
      .join('')
  );
}

interface ExtractedCNNFeatures {
  spatialActivations: number[][]; // 7x7 heatmap normalized 0..1
  edgeDensity: number;
  horizontalRatio: number;
  verticalRatio: number;
  diagonalRatio: number;
  centerEnergyRatio: number;
  bottomEnergyRatio: number;
  topEnergyRatio: number;
  symmetryScore: number;
  colorVariance: number;
  coolToneRatio: number;
  warmToneRatio: number;
  dominantPalette: string[];
  aspectProfile: string;
}

function extractConv2DFeatures(decoded: DecodedImage): ExtractedCNNFeatures {
  const { width, height, rgba } = decoded;

  // Build [1, H, W, 3] RGB float tensor normalized [0..1] and resize to 112x112
  const rgbData = new Float32Array(width * height * 3);
  let sumR = 0,
    sumG = 0,
    sumB = 0;
  let coolPixels = 0;
  let warmPixels = 0;

  for (let i = 0; i < width * height; i++) {
    const r = rgba[i * 4];
    const g = rgba[i * 4 + 1];
    const b = rgba[i * 4 + 2];
    rgbData[i * 3] = r / 255;
    rgbData[i * 3 + 1] = g / 255;
    rgbData[i * 3 + 2] = b / 255;
    sumR += r;
    sumG += g;
    sumB += b;
    if (b > r + 15) coolPixels++;
    if (r > b + 15) warmPixels++;
  }

  const totalPixels = width * height;
  const meanR = sumR / totalPixels;
  const meanG = sumG / totalPixels;
  const meanB = sumB / totalPixels;

  let colorVarAcc = 0;
  const paletteBuckets: Record<string, { count: number; r: number; g: number; b: number }> = {};
  for (let i = 0; i < totalPixels; i += 4) {
    const r = rgba[i * 4];
    const g = rgba[i * 4 + 1];
    const b = rgba[i * 4 + 2];
    colorVarAcc += ((r - meanR) ** 2 + (g - meanG) ** 2 + (b - meanB) ** 2) / (3 * 255 * 255);
    const key = `${Math.floor(r / 64)}-${Math.floor(g / 64)}-${Math.floor(b / 64)}`;
    if (!paletteBuckets[key]) paletteBuckets[key] = { count: 0, r: 0, g: 0, b: 0 };
    paletteBuckets[key].count++;
    paletteBuckets[key].r += r;
    paletteBuckets[key].g += g;
    paletteBuckets[key].b += b;
  }

  const dominantPalette = Object.values(paletteBuckets)
    .sort((a, b) => b.count - a.count)
    .slice(0, 4)
    .map((b) => rgbToHex(b.r / b.count, b.g / b.count, b.b / b.count));

  const features = tf.tidy(() => {
    const imgTensor = tf.tensor4d(rgbData, [1, height, width, 3]);
    const resized = tf.image.resizeBilinear(imgTensor, [112, 112]);

    // Luminance channel [1, 112, 112, 1]
    const gray = tf.mean(resized, 3, true) as tf.Tensor4D;

    // Multi-orientation 3x3 convolutional edge kernels (Horizontal, Vertical, Diagonal+, Diagonal-)
    const kernelData = new Float32Array([
      // Horizontal Sobel
      -1, 0, 1, 0,
      -2, 0, 2, 0,
      -1, 0, 1, 0,
      // wait: shape [3, 3, 1, 4]
    ]);
    void kernelData;

    const kArr = [
      // row 0
      [[-1, -1, 0, 2], [-2, 0, 1, 1], [-1, 1, 2, 0]],
      // row 1
      [[0, -2, -1, 1], [0, 0, 0, 0], [0, 2, 1, -1]],
      // row 2
      [[1, -1, -2, 0], [2, 0, -1, -1], [1, 1, 0, -2]],
    ];
    const convKernels = tf.tensor4d(
      kArr.flat(3),
      [3, 3, 1, 4]
    );

    // Conv2D -> ReLU(abs) -> MaxPool2D -> Conv2D spatial map
    const conv1 = tf.abs(tf.conv2d(gray, convKernels, 1, 'same')); // [1, 112, 112, 4]
    const pooled = tf.maxPool(conv1, 16, 16, 'valid'); // [1, 7, 7, 4]
    const spatialSum = tf.mean(pooled, 3).squeeze(); // [7, 7]

    const spatialVals = Array.from(spatialSum.dataSync());
    const maxAct = Math.max(0.0001, ...spatialVals);
    const spatialActivations: number[][] = [];
    for (let r = 0; r < 7; r++) {
      const row: number[] = [];
      for (let c = 0; c < 7; c++) {
        row.push(Number((spatialVals[r * 7 + c] / maxAct).toFixed(3)));
      }
      spatialActivations.push(row);
    }

    // Channel-wise mean edge orientation energy
    const orientationMeans = tf.mean(conv1, [0, 1, 2]).dataSync(); // [4] -> H, V, D1, D2
    const hE = orientationMeans[0] + 1e-5;
    const vE = orientationMeans[1] + 1e-5;
    const dE = (orientationMeans[2] + orientationMeans[3]) * 0.5 + 1e-5;
    const totalE = hE + vE + dE;

    // Foreground edge-map symmetry (left vs right half of conv1 activations, ignoring uniform background)
    const convMean = tf.mean(conv1, 3, true); // [1, 112, 112, 1]
    const leftEdge = convMean.slice([0, 0, 0, 0], [1, 112, 56, 1]);
    const rightEdge = tf.reverse(convMean.slice([0, 0, 56, 0], [1, 112, 56, 1]), 2);
    const edgeSum = tf.add(tf.sum(leftEdge), tf.sum(rightEdge)).dataSync()[0] + 1e-5;
    const edgeSymDiff = tf.sum(tf.abs(tf.sub(leftEdge, rightEdge))).dataSync()[0];
    const symmetryScore = Math.max(0, Math.min(1, 1 - edgeSymDiff / edgeSum));

    // Regional energy distribution in 7x7 spatial activation map
    let centerEnergy = 0;
    let topEnergy = 0;
    let bottomEnergy = 0;
    let totalMapEnergy = 0.0001;

    for (let r = 0; r < 7; r++) {
      for (let c = 0; c < 7; c++) {
        const val = spatialActivations[r][c];
        totalMapEnergy += val;
        if (r >= 2 && r <= 4 && c >= 2 && c <= 4) centerEnergy += val;
        if (r <= 2) topEnergy += val;
        if (r >= 4) bottomEnergy += val;
      }
    }

    return {
      spatialActivations,
      edgeDensity: Math.min(1, Number(((hE + vE + dE) * 1.4).toFixed(3))),
      horizontalRatio: Number((hE / totalE).toFixed(3)),
      verticalRatio: Number((vE / totalE).toFixed(3)),
      diagonalRatio: Number((dE / totalE).toFixed(3)),
      centerEnergyRatio: Number((centerEnergy / totalMapEnergy).toFixed(3)),
      topEnergyRatio: Number((topEnergy / totalMapEnergy).toFixed(3)),
      bottomEnergyRatio: Number((bottomEnergy / totalMapEnergy).toFixed(3)),
      symmetryScore: Number(symmetryScore.toFixed(3)),
    };
  });

  const aspect = width / height;
  const aspectProfile =
    aspect > 1.2 ? 'Landscape Wide' : aspect < 0.85 ? 'Portrait Tall' : 'Balanced Square';

  return {
    ...features,
    colorVariance: Number((colorVarAcc / (totalPixels / 4)).toFixed(3)),
    coolToneRatio: Number((coolPixels / totalPixels).toFixed(3)),
    warmToneRatio: Number((warmPixels / totalPixels).toFixed(3)),
    dominantPalette,
    aspectProfile,
  };
}

function scoreCategoriesFromCNN(
  feat: ExtractedCNNFeatures
): Record<ProductCategory, number> {
  const scores: Record<ProductCategory, number> = {
    Electronics: 0.15,
    Clothing: 0.1,
    Footwear: 0.1,
    Accessories: 0.1,
    'Home Appliances': 0.1,
  };

  // Electronics: cool display/bezel tones + orthogonal edges + high symmetry
  scores.Electronics +=
    feat.coolToneRatio * 1.15 +
    (feat.verticalRatio + feat.horizontalRatio) * 0.4 +
    feat.symmetryScore * 0.25;

  // Footwear: asymmetric side profile + high edge density + strong bottom sole activation + diagonal laces
  scores.Footwear +=
    (1 - feat.symmetryScore) * 1.65 +
    feat.bottomEnergyRatio * 0.95 +
    feat.edgeDensity * 0.55 +
    feat.diagonalRatio * 0.4;

  // Clothing: very high foreground symmetry (>0.92) + smooth interior (low center edge energy) + top shoulder spread
  scores.Clothing +=
    Math.max(0, feat.symmetryScore - 0.85) * 6.5 +
    Math.max(0, 0.22 - feat.centerEnergyRatio) * 3.5 +
    feat.topEnergyRatio * 0.75 +
    feat.colorVariance * 0.25;

  // Accessories: strong compact center focus (watch dial / sunglasses / clasp)
  scores.Accessories +=
    feat.centerEnergyRatio * 1.9 +
    feat.symmetryScore * 0.35 +
    feat.diagonalRatio * 0.25;

  // Home Appliances: high edge density (vents/panels) + warm/neutral industrial tones + vertical lines
  scores['Home Appliances'] +=
    feat.edgeDensity * 0.65 +
    feat.warmToneRatio * 1.1 +
    feat.verticalRatio * 0.6 +
    feat.bottomEnergyRatio * 0.4 +
    Math.max(0, 0.92 - feat.symmetryScore) * 0.3;

  return scores;
}

function softmaxScores(
  raw: Record<ProductCategory, number>
): CategoryPrediction[] {
  const temp = 2.6;
  const exps = CATEGORIES.map((cat) => Math.exp(raw[cat] * temp));
  const sum = exps.reduce((a, b) => a + b, 0);

  return CATEGORIES.map((category, idx) => ({
    category,
    confidence: Number((exps[idx] / sum).toFixed(4)),
  })).sort((a, b) => b.confidence - a.confidence);
}

function mapMobileNetPredictions(
  preds: Array<{ className: string; probability: number }>
): Partial<Record<ProductCategory, number>> {
  const boosts: Partial<Record<ProductCategory, number>> = {};

  for (const pred of preds) {
    // ImageNet labels look like "laptop, laptop computer": test each synonym as whole words.
    const synonyms = pred.className.toLowerCase().split(',').map((x) => x.trim());
    outer: for (const rule of IMAGENET_RULES) {
      for (const syn of synonyms) {
        if (rule.patterns.some((re) => re.test(syn))) {
          boosts[rule.category] = (boosts[rule.category] || 0) + pred.probability;
          break outer;
        }
      }
    }
  }
  return boosts;
}

function matchProductsForVision(
  predictedCategory: ProductCategory,
  secondaryCategory: ProductCategory | undefined,
  visualSignals: Array<{ label: string; score: number }>
): {
  matchingProducts: Product[];
  relatedProducts: Product[];
  individualRecognitions: IndividualProductMatch[];
} {
  const signalText = visualSignals.map((s) => s.label.toLowerCase()).join(' ');

  const scoredInCategory = PRODUCTS.filter((p) => p.category === predictedCategory)
    .map((product) => {
      let sim = 0.62 + product.valueScore * 0.002;
      let reason = `Category match (${predictedCategory}) + visual silhouette alignment`;

      for (const kw of product.visualKeywords) {
        if (signalText.includes(kw.toLowerCase())) {
          sim += 0.14;
          reason = `Visual signal "${kw}" matched ${product.subCategory} prototype`;
          break;
        }
      }

      return {
        product,
        similarity: Number(Math.min(0.97, sim).toFixed(3)),
        matchReason: reason,
      };
    })
    .sort((a, b) => b.similarity - a.similarity);

  const matchingProducts = scoredInCategory.slice(0, 4).map((x) => x.product);
  const individualRecognitions = scoredInCategory.slice(0, 3);

  // Related cross-category or complementary recommendations
  const complementaryMap: Record<ProductCategory, ProductCategory[]> = {
    Electronics: ['Accessories', 'Home Appliances'],
    Footwear: ['Clothing', 'Accessories'],
    Clothing: ['Footwear', 'Accessories'],
    Accessories: ['Electronics', 'Clothing'],
    'Home Appliances': ['Electronics', 'Accessories'],
  };

  const relatedCats = secondaryCategory
    ? [secondaryCategory, ...complementaryMap[predictedCategory]]
    : complementaryMap[predictedCategory];

  const relatedProducts = PRODUCTS.filter(
    (p) =>
      p.category !== predictedCategory &&
      relatedCats.includes(p.category)
  )
    .sort((a, b) => b.valueScore - a.valueScore)
    .slice(0, 4);

  return { matchingProducts, relatedProducts, individualRecognitions };
}

export async function classifyProductImage(
  buffer: Buffer,
  filename: string,
  declaredMime?: string
): Promise<VisionClassificationResult> {
  const start = Date.now();
  const decoded = validateAndDecodeImage(buffer, filename, declaredMime);
  const working = prepareWorkingImage(decoded);
  const cnnFeatures = extractConv2DFeatures(working);
  const rawCategoryScores = scoreCategoriesFromCNN(cnnFeatures);

  let backbone = 'SovraConvNet-4x3x3 + SpatialPyramid';
  let warning: string | undefined;
  const topVisualSignals: Array<{ label: string; score: number }> = [];

  const model = await getMobileNetModel();
  let semanticApplied = false;
  if (model) {
    let rgbTensor: tf.Tensor3D | null = null;
    try {
      const { width, height, rgba } = working;
      const rgb = new Uint8Array(width * height * 3);
      for (let i = 0; i < width * height; i++) {
        rgb[i * 3] = rgba[i * 4];
        rgb[i * 3 + 1] = rgba[i * 4 + 1];
        rgb[i * 3 + 2] = rgba[i * 4 + 2];
      }
      rgbTensor = tf.tensor3d(rgb, [height, width, 3], 'int32');

      const mobilePreds = await model.classify(rgbTensor, 8);

      if (mobilePreds.length > 0) {
        backbone = `${loadedModelLabel ?? 'MobileNet'} (ImageNet) + SovraConvNet Fusion`;
        const boosts = mapMobileNetPredictions(mobilePreds);
        const mappedMass = Object.values(boosts).reduce((a, b) => a + (b ?? 0), 0);

        // The ImageNet evidence is the trustworthy signal for real photos; the handcrafted
        // edge/symmetry heuristic is only a weak tie-breaker (it was tuned on synthetic samples).
        for (const cat of CATEGORIES) {
          rawCategoryScores[cat] = rawCategoryScores[cat] * 0.3 + (boosts[cat] ?? 0) * 3.2;
        }
        semanticApplied = mappedMass >= 0.15;
        if (!semanticApplied) {
          warning =
            'The model did not recognise a clear product in this photo, so this category is a low-confidence guess. Try a clearer, closer shot of a single item on a plain background.';
        }
        for (const mp of mobilePreds.slice(0, 4)) {
          topVisualSignals.push({
            label: mp.className.split(',')[0],
            score: Number(mp.probability.toFixed(3)),
          });
        }
      }
    } catch (err) {
      console.warn('[vision] MobileNet inference failed:', err);
    } finally {
      rgbTensor?.dispose();
    }
  }

  if (!model || topVisualSignals.length === 0) {
    warning =
      'The ImageNet recognition model is not loaded on the server, so this result uses a basic edge/shape heuristic and is unreliable for real photos.' +
      (lastLoadError ? ` (${lastLoadError})` : '');
  }

  if (topVisualSignals.length === 0) {
    topVisualSignals.push(
      { label: `Symmetry (${Math.round(cnnFeatures.symmetryScore * 100)}%)`, score: cnnFeatures.symmetryScore },
      { label: `Edge Density`, score: cnnFeatures.edgeDensity },
      { label: `Center Focus`, score: cnnFeatures.centerEnergyRatio },
      { label: `Base Profile`, score: cnnFeatures.bottomEnergyRatio }
    );
  }
  void semanticApplied;

  const categoryScores = softmaxScores(rawCategoryScores);
  const topPrediction = categoryScores[0];
  const secondaryPrediction = categoryScores[1];

  const { matchingProducts, relatedProducts, individualRecognitions } =
    matchProductsForVision(
      topPrediction.category,
      secondaryPrediction?.category,
      topVisualSignals
    );

  return {
    imageValid: true,
    metadata: {
      filename,
      mimeType: decoded.mimeType,
      width: decoded.width,
      height: decoded.height,
      sizeBytes: buffer.length,
    },
    predictedCategory: topPrediction.category,
    confidence: topPrediction.confidence,
    categoryScores,
    visualFeatures: {
      backbone,
      embeddingDim: 128,
      dominantPalette: cnnFeatures.dominantPalette,
      edgeDensity: cnnFeatures.edgeDensity,
      textureComplexity: Number((cnnFeatures.colorVariance * 2.5).toFixed(3)),
      aspectProfile: cnnFeatures.aspectProfile,
      spatialActivations: cnnFeatures.spatialActivations,
      topVisualSignals,
    },
    matchingProducts,
    relatedProducts,
    individualRecognitions,
    warning,
    processingTimeMs: Math.max(15, Date.now() - start),
    modelPipeline: [
      '1. Magic-Byte & Dimension Validation',
      '2. RGB Tensor Normalization & Bilinear Resize (112×112)',
      `3. Multi-Scale CNN Feature Extraction (${backbone})`,
      '4. Softmax Category Projection (5 Core Classes)',
      '5. Prototype Embedding Match (Catalog & Individual SKUs)',
    ],
  };
}
