import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { defaultV6GateConfig, loadReferenceIndex } from "@tilawa/core";
import type { CheckerEvent, PhraseAsset, ReferenceAssetV6 } from "@tilawa/core";
import { createEngine } from "../src/session.js";
import type { SessionPolicy } from "../src/session.js";
import type { InferenceBackend, LoadedModel, Tensor } from "../src/model.js";
import { MEL_BINS, RunningCmvnBuffer } from "../src/v6-cmvn.js";
import type { V6StreamManifest } from "../src/v6-listener.js";
import type { V6Verifier } from "../src/v6-verifier.js";

const core = (p: string) => new URL(`../../core/assets/${p}`, import.meta.url);
const index = loadReferenceIndex(JSON.parse(readFileSync(core("ref-v6-45.json"), "utf8")) as ReferenceAssetV6);
const phrases = JSON.parse(readFileSync(core("phrases-v1.json"), "utf8")) as PhraseAsset;
const tokens = [...index.tokens].join("");
const FRAMES = 8; // 40 ms frames a model run emits
const manifest: V6StreamManifest = {
  schema: 3, id: "scripted", file: "", inventory: index.inventoryId, vocabSize: tokens.length + 1, tokens,
  sampleRate: 16000, frameMs: 40, auxFrameMs: 20, chunkFrames20ms: FRAMES * 2, leftContextFrames20ms: 0, rightContextFrames20ms: 0,
  inputWindow10ms: FRAMES * 4 + 13, stride10ms: FRAMES * 4, inputNames: ["fbank"],
  outputNames: ["stream_phonemes", "vad_probs", "prosody_holds", "signal_quality"], stateShapes: [], stateDtypes: [],
};

/** A stream model that "hears" `heard`, one phoneme (or null for silence) per 40 ms, whatever the audio is. */
const scripted = (heard: (string | null)[]): InferenceBackend => {
  let at = 0;
  const tensor = (data: Float32Array): Tensor => ({ type: "float32", data, dims: [data.length] });
  return {
    name: "scripted",
    async run() {
      const lp = new Float32Array(FRAMES * manifest.vocabSize).fill(-20);
      const vad = new Float32Array(FRAMES * 6).fill(-20);
      for (let f = 0; f < FRAMES; f++) {
        const p = heard[at + f] ?? null;
        lp[f * manifest.vocabSize + (p ? tokens.indexOf(p) + 1 : 0)] = -0.001;
        for (const half of [0, 3]) vad[f * 6 + half + (p ? 1 : 0)] = -0.001;
      }
      at += FRAMES;
      return { stream_phonemes: tensor(lp), vad_probs: tensor(vad), prosody_holds: tensor(new Float32Array(FRAMES * 6)), signal_quality: tensor(new Float32Array(FRAMES * 2)) };
    },
    async release() {},
  };
};

const words = (surah: number, from: number, to: number) => index.words.filter((w) => w.surah === surah && w.ayah >= from && w.ayah <= to);
/** Each word's phonemes for 160 ms each, then `pauseS` of silence. */
const recite = (said: ReturnType<typeof words>, pauseS: number) => said.flatMap((w) => [
  ...[...index.phonemes.slice(w.start, w.end)].flatMap((p) => [p, p, p, null]),
  ...Array<null>(Math.round(pauseS * 25)).fill(null),
]);

/** Runs a free session over `heard`, in pushes of `pushS`. The verifier agrees with a mistake as long as it gets its audio; its call number `failAt` throws. */
async function run(heard: (string | null)[], { policy, pushS = 1, failAt }: { policy?: SessionPolicy; pushS?: number; failAt?: number } = {}) {
  const crops: boolean[] = [];
  let cmvn: RunningCmvnBuffer | undefined;
  const verifier = {
    manifest,
    async verifyCandidate(span: { start10ms: number; end10ms: number; phraseStart10ms?: number; phraseEnd10ms?: number }, buffer: RunningCmvnBuffer) {
      cmvn = buffer;
      const got = buffer.slice(span.phraseStart10ms ?? span.start10ms, span.phraseEnd10ms ?? span.end10ms);
      crops.push(got !== null);
      if (crops.length === failAt) throw new Error("verifier failed");
      return got ? [{ errorClass: "omitted_word", features: { verifierLlr: 1 }, gate: { state: "confirmed" } }] : [];
    },
  } as unknown as V6Verifier;
  const model = { backend: scripted(heard), manifest, verifier, gate: defaultV6GateConfig(), supported: ["omitted_word"] } as unknown as LoadedModel;
  const session = createEngine({ reference: index, phrases, model }).startFreeRecitation(policy);
  const samples = Float32Array.from({ length: (heard.length + FRAMES) * 640 }, (_, i) => Math.sin(i * i / 9e6) * 0.1);
  const step = pushS * 16000;
  for (let i = 0; i < samples.length; i += step) {
    const pushed = session.pushAudio(samples.subarray(i, i + step), 16000);
    if (failAt) await pushed.catch(() => undefined);
    else await pushed;
  }
  await session.end();
  return { mistakes: session.mistakes().map((e: CheckerEvent) => `${e.errorClass} ${e.location.ayah}:${e.location.word}`), crops, cmvn };
}

/** 10 ms frames the buffer has room for. */
const room = (buffer: RunningCmvnBuffer) => (Reflect.get(buffer, "norm82") as Float32Array).length / 82;

describe("a long session", () => {
  it("crops the same features after forgetting the frames before them", () => {
    const whole = new RunningCmvnBuffer({ initialCapacity: 64 });
    const trimmed = new RunningCmvnBuffer({ initialCapacity: 64 });
    for (let i = 0; i < 100; i++) {
      const frames = Float32Array.from({ length: 10 * MEL_BINS }, (_, k) => -8 + Math.sin(k * (i + 1)));
      whole.push(frames);
      trimmed.push(frames);
      trimmed.dropBefore(trimmed.length - 100);
    }
    expect(trimmed.length).toBe(1000);
    expect(room(trimmed)).toBe(128);
    expect(room(whole)).toBe(1024);
    const vad = new Float32Array(500 * 3);
    for (const [a, b] of [[900, 950], [950, 1000], [905, 1300]]) {
      expect(trimmed.slice(a, b)).toEqual(whole.slice(a, b));
      expect(trimmed.sliceWithSilenceTrim(a, b, a, b, vad, 500, 16, 600, 30, 40)).toEqual(whole.sliceWithSilenceTrim(a, b, a, b, vad, 500, 16, 600, 30, 40));
    }
    expect(trimmed.slice(899, 950)).toBeNull();
    expect(trimmed.sliceWithSilenceTrim(899, 950, 899, 950)).toBeNull();
    expect(whole.slice(-5, 20)).toEqual(whole.slice(0, 20));
  });

  const said = words(2, 282, 282);
  const omitted = said.filter((w) => w.word !== 20);

  // Two seconds a word: this omission is confirmed about 40 words, and over a minute, after it.
  it.each([1, 600])("verifies an omission confirmed long after it, in pushes of %i s", async (pushS) => {
    const { mistakes, crops } = await run(recite(omitted.slice(0, 75), 0.8), { pushS });
    expect(mistakes).toEqual(["omitted_word 282:20"]);
    expect(crops.length).toBeGreaterThan(0);
    expect(crops).not.toContain(false);
  });

  it.each([false, true])("keeps minutes of features, not all of them (pronunciation: %s)", async (pronunciation) => {
    const heard = recite([...omitted, ...words(2, 283, 286)], 0.8);
    const { crops, cmvn } = await run(heard, { policy: { pronunciation } });
    expect(heard.length / 25).toBeGreaterThan(400);
    expect(cmvn!.length).toBeGreaterThan(40_000);
    expect(room(cmvn!)).toBeLessThanOrEqual(32_768);
    expect(crops).not.toContain(false);
  }, 30_000);

  it("keeps the words whose pronunciation is still unchecked after the verifier failed", async () => {
    // One push of 200 s, whose first check throws, then one of silence.
    const heard = recite(words(2, 283, 286), 0.8).slice(0, 200 * 25);
    const { crops } = await run([...heard, ...Array<null>(200 * 25).fill(null)], { policy: { pronunciation: true }, pushS: 200, failAt: 1 });
    expect(crops.length).toBeGreaterThan(25);
    expect(crops).not.toContain(false);
  }, 30_000);
});
