import { Tensor } from '@litertjs/core';
import { loadSonicPulseModels } from './liteRtRuntime.js';

const AUDIO_SAMPLE_COUNT = 80000;
const EMBEDDING_SIZE = 1024;
const SOUND_CLASS_COUNT = 50;

/**
 * Execute a LiteRT model with one Float32 input tensor.
 */
async function runModel(model, inputData, inputShape) {
    const inputTensor = new Tensor(inputData, inputShape);
    let outputTensors = [];

    try {
        outputTensors = await model.run([inputTensor]);

        if (!outputTensors || !outputTensors[0]) {
            throw new Error('The model returned no output tensor.');
        }

        const outputData = await outputTensors[0].data();

        return new Float32Array(outputData);
    } finally {
        inputTensor.delete();

        for (const tensor of outputTensors) {
            tensor.delete();
        }
    }
}

/**
 * Recognize sounds from five seconds of audio.
 *
 * Input:
 * Float32Array containing 80,000 mono samples at 16 kHz.
 */
export async function predictAudioSamples(audioSamples) {
    if (!(audioSamples instanceof Float32Array)) {
        throw new TypeError('Audio input must be a Float32Array.');
    }

    if (audioSamples.length !== AUDIO_SAMPLE_COUNT) {
        throw new RangeError(
            `Expected ${AUDIO_SAMPLE_COUNT} samples, received ${audioSamples.length}.`
        );
    }

    for (let i = 0; i < audioSamples.length; i++) {
        if (!Number.isFinite(audioSamples[i])) {
            throw new Error(`Invalid audio sample at index ${i}.`);
        }
    }

    const models = await loadSonicPulseModels();

    // Stage 1: Extract the YAMNet embedding.
    const embedding = await runModel(
        models.embeddingModel,
        audioSamples,
        [AUDIO_SAMPLE_COUNT]
    );

    if (embedding.length !== EMBEDDING_SIZE) {
        throw new Error(
            `Expected ${EMBEDDING_SIZE} embedding values, received ${embedding.length}.`
        );
    }

    // Stage 2: Classify the embedding.
    const scores = await runModel(
        models.classifierModel,
        embedding,
        [1, EMBEDDING_SIZE]
    );

    if (scores.length !== SOUND_CLASS_COUNT) {
        throw new Error(
            `Expected ${SOUND_CLASS_COUNT} class scores, received ${scores.length}.`
        );
    }

    // Find the class with the highest score.
    let topClassIndex = 0;

    for (let i = 1; i < scores.length; i++) {
        if (scores[i] > scores[topClassIndex]) {
            topClassIndex = i;
        }
    }

    return {
        topClassIndex,
        topScore: scores[topClassIndex],
        scores,
        embeddingSize: embedding.length,
        classCount: scores.length,
    };
}
