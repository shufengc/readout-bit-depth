# Readout precision and decoding

A noisy measurement contains more information than its sign. This project asks how many bits of that information a decoder needs, and which choices explain the remaining errors.

## Readout

A syndrome is a parity-check result. Its analog readout is a noisy value near either minus one or plus one. The sign gives a binary decision. The distance from zero indicates its reliability.

Hard readout stores only the sign. Quantized readout also stores a bin for the magnitude. Two reliability bits allow up to four magnitude bins. They require three stored bits after including the sign. The legacy uniform grid uses fewer active bins.

The decoder gives each bin a weight. A calibrated weight uses the bin's probability under each possible input bit. These experiments use the known simulated channel. They do not estimate weights from a finite calibration sample. A large weight means stronger evidence. The uniform-magnitude quantizer uses evenly spaced thresholds and optimizes their spacing. The MI-optimal quantizer adjusts each threshold.

Mutual information measures how much the quantized value tells us about the input bit. Maximizing it gives one design rule. It does not guarantee the lowest error rate for every code and decoder.

## Experiments

| System | Purpose |
|---|---|
| Surface code with matching | Test readout precision across code distance and noise |
| Repetition memory with exact inference and matching | Separate quantization loss from decoder loss |
| Classical LDPC code with belief propagation | Test the same readout choices in a classical receiver |

The surface experiment models bit flips and Gaussian readout noise. It includes repeated noisy checks and a perfect final syndrome. It does not model faulty quantum gates or hardware readout dynamics.

Matching selects a low-cost error explanation. The exact repetition decoder sums probabilities of error histories that imply the same logical outcome. Comparing them with the same readout measures decoder loss. Comparing two readouts with the same decoder measures readout loss.

Calibration tests hold the bins fixed and change only their weights. Bin-placement tests give both quantizers the same storage budget and calibrated weights. This prevents a poorly weighted baseline from making another quantizer look better.

## Accuracy target

A logical error means that the decoder returns the wrong stored logical state after the memory experiment. Each quantized readout is compared with continuous readout on the same samples.

The target allows at most 5 percent more logical errors. The upper end of a paired 95 percent ratio interval must be at most 1.05. A crossing interval means the current data leave the decision unresolved.

The LDPC bit-depth study also measures the SNR needed to reach a chosen block error rate. Recovering a large share of the SNR gain does not establish the surface-code 5 percent target. The two measurements answer different questions.

## Interpretation

The completed surface grid shows that two reliability bits exceed the accuracy target in some settings. Three reliability bits meet the target in every tested cell through code distance 9. Each interval applies to one comparison. The earlier distance 11 scan leaves one three-bit result unresolved.

Calibrated uniform and MI-optimal bins have no consistent winner across the measured settings. Exact repetition decoding separates the remaining quantization loss from decoder loss.

The new repetition grid retains unresolved three-bit comparisons. A small Matching penalty relative to quantized ML leaves a separate loss relative to continuous readout. [Repetition results](package-c-repetition.md) report both quantities.

The distance scan also increases storage duration because the number of rounds equals code distance. The LDPC length scan changes the code matrix. Both limits belong with the results.

The contribution is a controlled comparison of precision, calibration and decoding. Published work already establishes the benefit of soft readout and studies finite precision.

## Sources

Course topics include mutual information, soft-decision decoding, trellis inference, belief propagation and syndrome measurements. The numerical evidence is in the package result tables.

Related studies are [Improved quantum error correction using soft information](https://arxiv.org/abs/2107.13589) and [Soft information decoding with superconducting qubits](https://arxiv.org/abs/2411.16228).
