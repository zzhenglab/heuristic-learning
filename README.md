Heuristic learning in chemistry with AI agents
===============================================

![Benzene C–H force and the effect of thiol class on selectivity. For o-toluenethiol, the full program predicts the measured direction of change.](docs/cover.svg)

An AI agent proposes a Python rule, receives its prediction error and revises the rule. For each of nine chemical problems, [programs](programs) contains the common starting rule and four selected programs each for HL and augmented HL. The selected programs run on a CPU.

Both examples run with NumPy alone.

~~~sh
python force.py
python predict.py
~~~

**Benzene.** For hydrogen 8 in [frame 62](examples/benzene_62.xyz) of MD17 benzene, [force.py](force.py) gives a force sign of −1 from the C–H inclination alone. Adding one third of the difference between neighbouring twists gives +1, in agreement with the reference force projected onto the local ring normal.

**Suzuki–Miyaura coupling.** For aryl triflate 1c and boronic ester 2b, [predict.py](predict.py) ranks four bases by predicted product UV peak area. Iteration 2 favours Et₃N and iteration 4 favours CsF. The measured areas were 73.27% and 95.00%, respectively. Run `python predict.py CsF` for the two predictions for CsF.

Installation
------------

Tested with CPython 3.8.10 on Windows 11 x64, AMD Ryzen 7 5800H and 16 GB RAM. Installation took about three minutes.

~~~powershell
py -3.8 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
~~~

Benzene energies and forces
--------------------------

~~~sh
python xyz.py examples/benzene.xyz
python xyz.py examples/benzene.xyz --forces
python cpu.py examples/benzene.xyz
~~~

The first energy command returns `Frame 1   -146524.071772 kcal/mol` in about two seconds. Provide one or more benzene geometries in XYZ format with Cartesian coordinates in Å. Forces are in kcal mol⁻¹ Å⁻¹.

`cpu.py` reports median wall and CPU time per geometry in microseconds. It uses one numerical thread, two warm-up calls, batches of 128 geometries and seven repeats. File reading is excluded. Use `--forces` to time forces.

Activation barriers
-------------------

~~~sh
python evaluate.py barrier --candidate programs/barrier/initial.py
python evaluate.py barrier --run 1
~~~

The first command returns `Development MAE 10.52615220`. The second fits the first selected augmented HL program and returns `barrier augmented 1 MAE 1.72028204` in about seven seconds. Both errors are in kcal/mol.

Run `python test_examples.py` to check the benzene, coupling and scoring examples.

Chemical rules
--------------

| Example | Program |
| --- | --- |
| Supply of two elements by one precursor | [Score multiplier](programs/precursors/development/iteration_02.py) |
| Nitrogen balance in oxynitrides | [Allocation to Si₃N₄ and AlN](analysis/inorganic.py) |
| Aromatic C–H force | [Inclination and neighbouring twists](analysis/geometry.py) |
| Thiol addition to N-acylimines | [Imine effect by thiol class](analysis/selectivity.py) |
| Suzuki–Miyaura coupling | [Iteration 2](programs/suzuki/development/run_1/iteration_02.py) and [iteration 4](programs/suzuki/development/run_1/iteration_04.py) |
| Sequential selection of amination conditions | [Expected improvement](analysis/policy.py) |

Run `python analysis/chemistry.py barrier` to compare changes in the leaving group and incoming anion in matched test reactions. See [Evaluation](evaluation.md) for the other examples.

[Task goals](goals.md) describe how to propose and select a rule. Open [index.html](index.html) locally to explore the force predictions and compare bases for the coupling reaction.

[MIT](LICENSE) applies to the original code. The respective sources specify the terms for external datasets and software.

Acknowledgements
----------------

We thank [Jiayi Weng](https://github.com/Trinkle23897) for sharing the ideas behind heuristic learning in [*Learning Beyond Gradients*](https://trinkle23897.github.io/learning-beyond-gradients/). In this project, we developed and tested rules for nine chemical prediction tasks, using prediction errors to guide AI agents as they revised the rules.

For an example outside chemistry, see the comparison of a heuristic classifier with AlexNet on ImageNet in [*Beating Neural Nets with Code*](https://trinkle23897.github.io/beating-neural-nets/) and the accompanying [code on GitHub](https://github.com/Trinkle23897/beating-neural-nets).
