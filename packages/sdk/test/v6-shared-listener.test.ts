import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { defaultV6GateConfig, loadReferenceIndex } from "@tilawa/core";
import type { CheckerEvent, EngineEvent, PhraseAsset, PositionEvent, ReferenceAssetV6 } from "@tilawa/core";
import { createEngine } from "../src/session.js";
import type { Session } from "../src/session.js";
import type { InferenceBackend, LoadedModel, Tensor } from "../src/model.js";
import type { RunningCmvnBuffer } from "../src/v6-cmvn.js";
import type { V6StreamChunk, V6StreamManifest } from "../src/v6-listener.js";
import type { V6Verifier } from "../src/v6-verifier.js";

const core = (p: string) => new URL(`../../core/assets/${p}`, import.meta.url);
const index = loadReferenceIndex(JSON.parse(readFileSync(core("ref-v6-45.json"), "utf8")) as ReferenceAssetV6);
const phrases = JSON.parse(readFileSync(core("phrases-v1.json"), "utf8")) as PhraseAsset;
const tokens = [...index.tokens].join("");
const FRAMES = 8; // 40 ms frames a model run emits
const manifest: V6StreamManifest = {
  schema: 3, id: "scripted", file: "", inventory: index.inventoryId, vocabSize: tokens.length + 1, tokens,
  sampleRate: 16000, frameMs: 40, auxFrameMs: 20, chunkFrames20ms: FRAMES * 2, leftContextFrames20ms: 0, rightContextFrames20ms: 0,
  inputWindow10ms: FRAMES * 4 + 13, stride10ms: FRAMES * 4, inputNames: ["fbank", "at"],
  outputNames: ["stream_phonemes", "vad_probs", "prosody_holds", "signal_quality", "at_out"], stateShapes: [[1]], stateDtypes: ["float32"],
};

/** A stream model that "hears" `heard`, one phoneme (or null for silence) per 40 ms, whatever the audio is. Counts its runs. */
const scripted = (heard: (string | null)[]) => {
  const tensor = (data: Float32Array): Tensor => ({ type: "float32", data, dims: [data.length] });
  const backend = {
    name: "scripted",
    runs: 0,
    async run(feeds: Record<string, Tensor>) {
      backend.runs++;
      const at = (feeds.at.data as Float32Array)[0];
      const lp = new Float32Array(FRAMES * manifest.vocabSize).fill(-20);
      const vad = new Float32Array(FRAMES * 6).fill(-20);
      for (let f = 0; f < FRAMES; f++) {
        const p = heard[at + f] ?? null;
        lp[f * manifest.vocabSize + (p ? tokens.indexOf(p) + 1 : 0)] = -0.001;
        for (const half of [0, 3]) vad[f * 6 + half + (p ? 1 : 0)] = -0.001;
      }
      return {
        stream_phonemes: tensor(lp), vad_probs: tensor(vad), prosody_holds: tensor(new Float32Array(FRAMES * 6)),
        signal_quality: tensor(new Float32Array(FRAMES * 2)), at_out: tensor(Float32Array.of(at + FRAMES)),
      };
    },
    async release() {},
  };
  return backend;
};

const passage = { surah: 114, fromAyah: 1, toAyah: 6 };
const words = index.words.filter((w) => w.surah === passage.surah);
/** An-Nas with one word left out: a phoneme every 200 ms, then the quiet that ends a take. */
const heard = [...words.filter((_, i) => i !== 5).flatMap((w) => [...index.phonemes.slice(w.start, w.end)].flatMap((p) => [p, p, p, p, null])), ...Array<null>(25).fill(null)];
const samples = Float32Array.from({ length: heard.length * 640 }, (_, i) => Math.sin((i * i) / 9e6) * 0.1);
const pushes = Array.from({ length: Math.ceil(samples.length / 4800) }, (_, i) => samples.subarray(i * 4800, (i + 1) * 4800));

/** An engine whose verifier decides `state` for every mistake, and keeps the features it was given. */
const setup = (state: "confirmed" | "rejected") => {
  const backend = scripted(heard);
  const crops: Float32Array[] = [];
  const verifier = {
    manifest,
    async verifyCandidate(span: { start10ms: number; end10ms: number; phraseStart10ms?: number; phraseEnd10ms?: number }, cmvn: RunningCmvnBuffer) {
      crops.push(cmvn.slice(span.phraseStart10ms ?? span.start10ms, span.phraseEnd10ms ?? span.end10ms)!.data);
      return [{ errorClass: "omitted_word", features: { verifierLlr: 1 }, gate: { state } }];
    },
  } as unknown as V6Verifier;
  const model = { backend: backend as InferenceBackend, manifest, verifier, gate: defaultV6GateConfig(), supported: ["omitted_word"] } as unknown as LoadedModel;
  return { engine: createEngine({ reference: index, phrases, model }), backend, crops };
};
const hearAll = async (engine: ReturnType<typeof setup>["engine"]) => {
  const listener = engine.startListener();
  // Without waiting, as a microphone does.
  const [tail, ...chunks] = await Promise.all([...pushes.map((push) => listener.pushAudio(push, 16000)), listener.end()].reverse());
  return { chunks: chunks.reverse(), tail };
};
const feed = async (session: Session, chunks: V6StreamChunk[][], tail?: V6StreamChunk[]) => {
  const events: EngineEvent[] = [];
  for (const each of chunks) events.push(...(await session.pushChunks(each)));
  return [...events, ...(await session.end(tail))];
};
const omissions = (events: EngineEvent[]) => events
  .filter((e): e is CheckerEvent => e.type === "checker" && e.errorClass === "omitted_word" && e.state !== "suspected")
  .map((e) => `${e.state} ${e.location.ayah}:${e.location.word}`);

describe("sessions that share a listener", () => {
  it.each([["confirmed", false], ["rejected", false], ["confirmed", true]] as const)("judge as one that hears the audio (verifier: %s, pronunciation: %s)", async (state, pronunciation) => {
    const alone = setup(state);
    const session = alone.engine.startMemorization(passage, { pronunciation });
    const expected: EngineEvent[] = [];
    for (const push of pushes) expected.push(...(await session.pushAudio(push, 16000)));
    expected.push(...(await session.end()));
    expect(omissions(expected)).toContain(`${state === "confirmed" ? "confirmed" : "uncertain"} 2:2`);

    const { engine, backend, crops } = setup(state);
    const { chunks, tail } = await hearAll(engine);
    const runs = backend.runs;
    for (let i = 0; i < 2; i++) {
      crops.length = 0;
      expect(await feed(engine.startMemorization(passage, { pronunciation }), chunks, tail)).toEqual(expected);
      expect(crops).toEqual(alone.crops);
    }
    expect(backend.runs).toBe(runs);
  });

  it("can begin and end in the middle of what the listener heard", async () => {
    const { engine, crops } = setup("confirmed");
    const heardAll = await hearAll(engine);
    const chunks = heardAll.chunks.flat();
    // From inside the first word to inside the last one.
    const part = chunks.slice(1, chunks.findLastIndex((ch) => ch.openPhoneme) + 1);
    const events = await feed(engine.startMemorization(passage), [part]);
    const whole = await feed(engine.startMemorization(passage), [chunks], heardAll.tail);
    const at = (es: EngineEvent[]) => es.find((e): e is PositionEvent => e.type === "position" && e.state === "locked" && e.observed[0].word.ayah === 3)!.timeMs;
    expect(at(events)).toBe(at(whole) - FRAMES * 40);
    expect(omissions(events)).toEqual(["confirmed 2:2"]);
    expect(crops[0]).toEqual(crops[1]);
    // The phoneme still sounding when it ends counts.
    const recorder = createEngine({ reference: index, phrases, model: { backend: scripted(heard), manifest, supported: [] } as unknown as LoadedModel, recordEvidence: true }).startMemorization(passage);
    await feed(recorder, [part]);
    const open = part.at(-1)!.openPhoneme!;
    expect(recorder.evidence().at(-1)!.phonemes).toEqual([{ ...open, start: open.start - FRAMES, end: open.end - FRAMES }]);
  });

  it("rejects audio and chunks in one session, a missing chunk, and one without features", async () => {
    const { engine } = setup("confirmed");
    const chunks = (await hearAll(engine)).chunks.flat();
    const fed = engine.startFreeRecitation();
    await fed.pushChunks(chunks.slice(0, 1));
    await expect(fed.pushAudio(pushes[0], 16000)).rejects.toThrow(/Cannot mix/);
    await expect(fed.pushChunks(chunks.slice(2, 3))).rejects.toThrow(/expected 8/);
    const heardAudio = engine.startFreeRecitation();
    await heardAudio.pushAudio(pushes[0], 16000);
    await expect(heardAudio.pushChunks(chunks)).rejects.toThrow(/Cannot mix/);
    await expect(heardAudio.end(chunks)).rejects.toThrow(/Cannot mix/);
    const [{ features10ms: _, ...bare }] = chunks;
    await expect(engine.startFreeRecitation().pushChunks([bare])).rejects.toThrow(/startListener/);
  });
});
