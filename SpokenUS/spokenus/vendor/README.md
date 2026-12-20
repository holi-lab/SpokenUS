# Vendored third-party code

Files in this folder come from other projects. Imports were rewritten to
`spokenus.vendor.*`; a file marked `modified` has other changes as well.

- `cosyvoice/`: [CosyVoice](https://github.com/FunAudioLLM/CosyVoice), Apache License 2.0.
- `matcha/`: [Matcha-TTS](https://github.com/shivammehta25/Matcha-TTS), MIT License.

Package `__init__.py` files are empty here, so importing one module does not
pull in the rest of the upstream package.

| File | Upstream commit | State | Note |
|---|---|---|---|
| `cosyvoice/cli/frontend.py` | 1822c5c | modified | modified for SpokenUS |
| `cosyvoice/flow/flow.py` | 1822c5c | unmodified |  |
| `cosyvoice/flow/flow_matching.py` | 1822c5c | unmodified |  |
| `cosyvoice/flow/DiT/dit.py` | 1822c5c | unmodified |  |
| `cosyvoice/flow/DiT/modules.py` | 1822c5c | unmodified |  |
| `cosyvoice/hifigan/generator.py` | 1822c5c | unmodified |  |
| `cosyvoice/hifigan/f0_predictor.py` | 1822c5c | unmodified |  |
| `cosyvoice/transformer/activation.py` | 1822c5c | unmodified |  |
| `cosyvoice/transformer/attention.py` | 1822c5c | unmodified |  |
| `cosyvoice/transformer/convolution.py` | 1822c5c | unmodified |  |
| `cosyvoice/transformer/embedding.py` | 1822c5c | unmodified |  |
| `cosyvoice/transformer/encoder_layer.py` | 1822c5c | unmodified |  |
| `cosyvoice/transformer/label_smoothing_loss.py` | 1822c5c | unmodified |  |
| `cosyvoice/transformer/positionwise_feed_forward.py` | 1822c5c | unmodified |  |
| `cosyvoice/transformer/subsampling.py` | 1822c5c | unmodified |  |
| `cosyvoice/transformer/upsample_encoder.py` | 1822c5c | unmodified |  |
| `cosyvoice/utils/class_utils.py` | 1822c5c | modified | SpokenUS: removed `get_model_type` and the four imports only it used |
| `cosyvoice/utils/common.py` | 1822c5c | modified | adds left-padding and sampling helpers used by SpokenUS |
| `cosyvoice/utils/file_utils.py` | 1822c5c | modified | modified for SpokenUS |
| `cosyvoice/utils/frontend_utils.py` | 1822c5c | unmodified |  |
| `cosyvoice/utils/mask.py` | 1822c5c | modified | adds `make_left_pad_mask` |
| `cosyvoice/dataset/dataset.py` | 9f27b42 | modified | SpokenUS: shards are no longer repeated to fill data-loading workers |
| `cosyvoice/utils/scheduler.py` | 9f27b42 | unmodified |  |
| `matcha/models/components/flow_matching.py` | dd9105b | unmodified |  |
| `matcha/models/components/decoder.py` | dd9105b | unmodified |  |
| `matcha/models/components/transformer.py` | dd9105b | unmodified |  |
| `matcha/utils/pylogger.py` | dd9105b | unmodified |  |
| `matcha/utils/audio.py` | dd9105b | unmodified |  |
