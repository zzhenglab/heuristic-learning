Design of a heuristic
=====================

Example goal
------------

The goal is to predict the forward activation barrier of an S<sub>N</sub>2 reaction in kcal/mol. The rule uses the substituents on the two carbons, the leaving group and the incoming anion. The objective is to minimize the mean absolute error on the development reactions.

`X` has six integer columns. The first two describe the attacked carbon and the next two describe the adjacent carbon. The latter carries one additional hydrogen. Substituent codes 0–4 denote H, NO₂, CN, CH₃ and NH₂. Leaving-group codes 0–2 denote F, Cl and Br. Incoming-anion codes 0–3 denote H, F, Cl and Br.

In the [initial rule](programs/barrier/initial.py), `fit(X, y)` returns the mean barrier of the fitting reactions as its first item. The evaluator passes this value as the state to `predict(state, X)`, which assigns the same barrier to every reaction. Subsequent rules can use the six input columns to distinguish reactions.

Task goals
----------

| Task | Input | Prediction | Loss |
| --- | --- | --- | --- |
| [suzuki](programs/suzuki/initial.py) | Two partners, ligand, base and solvent | Product UV peak area (%) | RMSE |
| [amination](programs/amination/initial.py) | Ligand, additive, base and aryl halide | Product yield (%) | RMSE |
| [hydration](programs/hydration/initial.py) | SMILES | Hydration free energy (kcal/mol) | RMSE |
| [logd](programs/logd/initial.py) | SMILES | log D at pH 7.4 | RMSE |
| [barrier](programs/barrier/initial.py) | Six reaction categories | Forward barrier (kcal/mol) | MAE |
| [benzene](programs/benzene/initial.py) | Six ring carbons followed by their hydrogens (Å) | Total energy (kcal/mol) | MAE |
| [modulus](programs/modulus/initial.py) | Composition, volume per atom and neighbour distances | log₁₀(Kᵥᵣₕ/GPa) | MAE |
| [perovskite](programs/perovskite/initial.py) | Five atomic numbers, lattice length and fractional coordinates | Formation energy (eV per cell) | MAE |
| [precursors](programs/precursors/initial.py) | Target formula | A complete precursor set | List error (%) |

Selection
---------

Each task used four independent runs per method. All HL runs began with the same rule and its development score. In augmented HL each agent proposed its own first rule using GPT-6.3 Astra with ultra reasoning.

Each agent received the task goal and the program interface. A separate evaluator returned development feedback after each proposal. The agents had no access to the test set, reference scores, other runs, publications or the internet.

~~~sh
python evaluate.py barrier --candidate programs/barrier/initial.py
python select_rule.py barrier programs/barrier/initial.py programs/barrier/hl_1.py
~~~

Pass successive proposal files to `select_rule.py` in chronological order. For the paired feedback experiment, `--constant` returns the same acknowledgement at every step. After twelve proposals, `--test` selects the earliest executable program with minimum development loss and evaluates it once on the test set. The scripts score supplied Python programs locally.
