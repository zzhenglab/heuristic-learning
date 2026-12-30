Evaluation
==========

The two benzene examples, the coupling predictor and the S<sub>N</sub>2 benchmark are included. For the other tabulated inputs, place the companion archive `HL_inputs.zip` next to `evaluate.py` and run the first command below. The archive adds the prepared partitions, molecular counts, reference predictions and losses under `data/`.

~~~sh
python -m zipfile -e HL_inputs.zip .
python evaluate.py suzuki --arm both
python results.py
~~~

The evaluator fits each selected program independently. Use `--arm hl` or `--arm augmented` and `--run 1` through `--run 4` to select one program. With `--candidate FILE` the evaluator fits only the development model and returns its development loss.

Benchmarks
----------

| Task | Observations and partition | Reference |
| --- | --- | --- |
| `suzuki` | [Suzuki–Miyaura screen](https://github.com/rxn4chemistry/rxn_yields), split 0 | [Yield-BERT](https://github.com/rxn4chemistry/rxn_yields) |
| `amination` | [Buchwald–Hartwig screen](https://github.com/rxn4chemistry/rxn_yields), FullCV_01 | Yield-BERT |
| `hydration` | [FreeSolv](https://github.com/MobleyLab/FreeSolv), O17 | [Chemprop](https://github.com/chemprop/chemprop) |
| `logd` | [LLM4SD](https://github.com/zyzisastudyreallyhardguy/LLM4SD), scaffold partition | ChemDFM descriptors |
| `barrier` | [Chemprop reaction benchmark](https://zenodo.org/records/10078142), barriers_sn2 | Chemprop |
| `benzene` | [MD17](https://www.sgdml.org/docs/datasets.html), benzene 2017 | [SchNet](https://github.com/atomistic-machine-learning/schnetpack) |
| `modulus` | [Matbench](https://github.com/materialsproject/matbench), log_kvrh fold 0 | [CGCNN](https://github.com/txie-93/cgcnn) |
| `perovskite` | Matbench, perovskites fold 0 | CGCNN |
| `precursors` | [SynthGPT](https://github.com/jschrier/SynthGPT), random_cv1 | Fine-tuned GPT-3.5 |

`results.py` averages the four test losses within each task, divides by its reference loss and averages over the nine tasks. The resulting relative losses are 0.7082 for HL and 0.6430 for augmented HL. It also summarizes the ten paired feedback comparisons, including [amination success](https://github.com/schwallergroup/bh-hte-ood), and the four MD17 energy comparisons. Reference losses are supplied as numerical inputs.

Base selection for Suzuki–Miyaura coupling
-----------------------------------------

~~~sh
python predict.py
python predict.py Et3N
~~~

The reaction pairs a quinolinyl triflate with a boronic ester in the presence of Pd(OAc)₂ and PCy₃ in THF and water. The four held-out bases are CsF, Et₃N, K₃PO₄ and NaOH. For each base, `predict(base)` returns the product UV peak areas predicted at iterations 2 and 4, in that order. Both values are percentages.

With the substrates, ligand and solvent fixed, each fitted kernel is linear in the base similarity. [coupling.py](analysis/coupling.py) sums the fitted contributions by base and retains the original response transformation. The [coefficients](examples/suzuki_1c_2b.npz) contain no measured test areas.

With the companion inputs installed, run `python analysis/coupling.py` to refit both complete programs, compare all eight predictions and print the measured areas. Add `--save` to regenerate the coefficients.

Program revisions
-----------------

~~~sh
python analysis/revisions.py selectivity
python analysis/revisions.py precursors
python analysis/revisions.py suzuki
python analysis/reactions.py --revisions
python analysis/chemistry.py barrier
python analysis/chemistry.py selectivity
~~~

| Analysis | Calculation |
| --- | --- |
| Thiol addition with a held-out reactant | Fit each of the 12 thiol addition programs with one imine or one thiol withheld in turn. The minimum development MAE is 0.1328 kcal/mol at iteration 11. |
| Matched reaction pairs | Match reactions differing in one group. Compute the median change for each of the four programs and average the medians. |
| Precursor selection | Fit the four precursor programs at iterations 1, 2, 4 and 11. The list error decreases from 21.29% to 20.20%. |
| Imine exchange with catalyst 5 | For catalyst 5, subtract the selectivity for I2 from that for I4 with each of the five thiols. |
| Base selection in Suzuki–Miyaura coupling | Predict each of four bases with the aryl triflate, boronic ester, tricyclohexylphosphine and THF. The selected base changes from Et₃N to CsF. |
| Base and ligand selection across runs | Refit the retained programs for all four runs. The mean shortfalls at iteration 12 are 2.39 and 2.26 percentage points for base and ligand selection. |

For Suzuki–Miyaura coupling, [reactions.py](analysis/reactions.py) uses the initial rule until the first executable proposal. Each file in `programs/suzuki/development/run_*` replaces the preceding rule at the indicated iteration. The four final programs enter at iterations 12, 12, 10 and 11, respectively.

The selected thiol addition program at iteration 11 is [selectivity.py](analysis/selectivity.py). [Matched comparisons](analysis/chemistry.py) report changes in the direction of each reactant exchange.

Chemical applications
---------------------

~~~sh
python analysis/precursors.py
python analysis/oxynitrides.py
python analysis/spice.py
python analysis/reactions.py --suzuki
python analysis/search.py --replay
python analysis/base_preference.py
~~~

| Analysis | Calculation | Expected result |
| --- | --- | --- |
| Precursors | Fit each of the five SynthGPT folds. Omit the two nitrogen rules after fitting. | 44/52 complete sets, 24/52 with both rules omitted |
| [Oxynitride balances](analysis/balance.py) | Compare the smallest sets of Si and Al donors at fixed background composition. | 41/52 when favouring Si₃N₄ and 27/52 when favouring AlN |
| Aromatic C–H forces | Average the sign accuracy of each of 500 molecules. | 75.37% for local inclination, 86.94% with neighbouring twists |
| [Thiol addition](https://github.com/Laboratoire-de-Chemoinformatique/3D-MIL-QSSR) | Fit 384 reactions and predict 216. Remove the imine–thiol interaction without refitting. | 77/130 imine exchanges, 70/130 after removal |
| Suzuki–Miyaura coupling | Refit four programs and compare their choices with the supplied Yield-BERT choices. | 37.28% lower shortfall for bases and 25.79% for ligands |
| [Amination screen](https://github.com/gomesgroup/olympus) | Repeat 200 HL searches from paired starts and compare with supplied [EDBO](https://github.com/b-shields/edbo) best yields. | Mean best yield at observation 20 of 95.96% for HL and 89.04% for EDBO |

`python analysis/search.py --example 0` prints the 20 reactions selected in the first amination search, in order. Omitting `--replay` computes the paired comparison from the supplied yields. [Base preference](analysis/base_preference.py) compares the three bases for 48 combinations of halide and additive after each observation in the same search.

Molecular geometries
--------------------

The two MD17 benzene 2017 examples use frame 252850 for energy and frame 62 for force direction. Run `python force.py` to compare the two sign predictions at atom 8. Here `h` is the C–H inclination in radians and `D` is the difference between the twists of adjacent carbon planes. Frame and atom numbers start at one. For the full energy tests, supply original [MD17](https://www.sgdml.org/docs/datasets.html) trajectories. For force signs from the original gradients, supply [SPICE 2.0.1](https://zenodo.org/records/10975225). These trajectory files are distributed separately by their authors.

~~~sh
python evaluate.py benzene --md17 md17_benzene2017.npz --arm both
python analysis/chemistry.py site --md17 md17_benzene2017.npz
python analysis/chemistry.py benzene --md17 md17_benzene2017.npz
python analysis/md17.py uracil md17_uracil.npz --train 250 --run 1
python analysis/spice.py --hdf5 SPICE-2.0.1.hdf5
~~~

The `site` command returns frame 62, atom 8, the first site at which the two rules disagree in trajectory order. The `benzene` calculation compares all 737,231 such sites with the projected force.

`analysis/md17.py` accepts `malonaldehyde`, `uracil`, `salicylic_acid` and `aspirin`. Use `--train 250` or `--train 1000`. Omit `--run` to fit all six energy programs. The first uracil program at 250 geometries gives an MAE of 0.570002 kcal/mol.
