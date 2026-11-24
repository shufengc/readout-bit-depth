# Project scope

The project measures how readout precision, calibration and decoder choice affect error correction. The required study uses Gaussian readout and reproducible simulations.

## Work packages

| Package | Scope |
|---|---|
| A | Shared readout bins, likelihood tables and calibration controls |
| B | Surface-code matching across readout precision, distance and noise |
| C | Exact repetition decoding against matching on the same samples |
| D | Classical LDPC decoding under the same quantizer definitions |

## Comparisons

Calibration comparisons hold bins fixed and change decoder weights. Bin-placement comparisons use equal stored bits and calibrated weights. Decoder comparisons hold readout fixed. Quantization comparisons hold the decoder fixed.

The surface target is a relative error increase of at most 5 percent against continuous readout. Decisions use paired 95 percent intervals. Results that cross the target remain unresolved.

## Protocols

The final surface grid is defined in `docs/spec-m2-comparison.md`. It uses a fixed sample budget and an explicit final data-flip layer. The earlier distance scan reaches code distance 11.

Repetition and LDPC runs retain the settings recorded with their data. Cross-system plots identify differences in noise, decoder and round convention.

Every published figure is derived from saved data. New simulations use separate output folders and declared seeds. Statistical uncertainty is described in `docs/paired-uncertainty.md`.

## Deliverables

The repository contains scientific code, results and English documentation. The course deliverables are the proposal and a 25-minute presentation. The proposal is due on November 25 and the presentation is on December 8.

The presentation explains the channel, decoder weights, controlled comparisons and observed limits. Qubit decay and circuit-level noise are optional extensions.
