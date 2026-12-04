import { loadLiteRt, loadAndCompile } from '@litertjs/core';

const WASM_DIRECTORY = '/litert-wasm/';

const MODEL_PATHS = {
    embedding: '/models/yamnet_embedding_extractor.tflite',
    classifier: '/models/sonicpulse_classifier_v2.tflite',
};

const ACCELERATOR = 'wasm';

let runtimePromise = null;
let modelsPromise = null;
let loadedModels = null;

/**
 * Initialize the LiteRT WebAssembly runtime.
 */
async function initializeLiteRt() {
    if (!runtimePromise) {
        runtimePromise = loadLiteRt(WASM_DIRECTORY).catch((error) => {
            runtimePromise = null;

            throw new Error(
                `LiteRT initialization failed: ${error.message}`
            );
        });
    }

    await runtimePromise;
}

/**
 * Load both SonicPulse machine learning models.
 */
export async function loadSonicPulseModels() {
    if (loadedModels) {
        return loadedModels;
    }

    if (!modelsPromise) {
        modelsPromise = (async () => {
            await initializeLiteRt();

            let embeddingModel = null;

            try {
                console.log('Loading YAMNet embedding extractor...');

                embeddingModel = await loadAndCompile(
                    MODEL_PATHS.embedding,
                    { accelerator: ACCELERATOR }
                );

                console.log('Loading SonicPulse V2 classifier...');

                const classifierModel = await loadAndCompile(
                    MODEL_PATHS.classifier,
                    { accelerator: ACCELERATOR }
                );

                loadedModels = {
                    embeddingModel,
                    classifierModel,
                    accelerator: ACCELERATOR,
                };

                console.log('Both SonicPulse models loaded.');

                return loadedModels;

            } catch (error) {
                if (embeddingModel) {
                    embeddingModel.delete();
                }

                throw new Error(
                    `SonicPulse model loading failed: ${error.message}`
                );
            }
        })().catch((error) => {
            modelsPromise = null;
            throw error;
        });
    }

    return modelsPromise;
}

/**
 * Release model resources.
 */
export function disposeSonicPulseModels() {
    if (!loadedModels) {
        return;
    }

    loadedModels.embeddingModel.delete();
    loadedModels.classifierModel.delete();

    loadedModels = null;
    modelsPromise = null;
    runtimePromise = null;

    console.log('SonicPulse models released.');
}