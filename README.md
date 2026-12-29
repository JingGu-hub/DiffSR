# Bridging Discrete and Continuous Search for Symbolic Regression

Bridging Discrete and Continuous Search for Symbolic Regression [*"Bridging Discrete and Continuous Search for Symbolic Regression"*].

## Abstract

Symbolic regression aims to discover interpretable expressions from data, yet existing methods face a dilemma: discrete search (e.g., genetic programming and MCTS) retains structured search memory but interrupts gradients at non-differentiable decisions, while continuous search allows end-to-end optimization but discards accumulated structural experience. 
To address this dilemma, we propose DiffSR, a differentiable, search-space-agnostic framework that keeps search discrete, gives decisions gradients, and preserves memory. DiffSR decouples search into a differentiable search module (DiffSearch) and an extrinsic search space (ESS) that carries discrete states and historical memory. The two are synchronized forward but decoupled backward: in the forward pass, DiffSearch outputs discrete decisions via a Gumbel-Softmax straight-through estimator, driving the evolution of ESS and updating its structured memory; in the backward pass, gradients of the fitting error are propagated only along the soft-weight path, while the discrete operations and memory updates of ESS are isolated from the computational graph. Instantiating ESS with MCTS and GP yields DiffMCTS and DiffGP. 
On six benchmark datasets, both surpass their baselines in accuracy and efficiency, with gains also on out-of-distribution generalization and real-world black-box regression.

## Overall Architecture

Overall architecture of DiffSR. DiffSR consists of two peer synchronized modules: (i) differentiable search and (ii) an extrinsic search space. The extrinsic search space explores in the discrete space through (iii) an exploration strategy (e.g., MCTS or GP) and maintains structured search memory; the differentiable search combines (iv) a differentiable interpreter and neural networks to convert fitting error into dense gradients.

<p align="center">
<img src="./figs/DiffSR.png" alt="DiffSR.png" align=center />
</p>

## Datasets

### UEA 30 archive time series datasets

* [UEA 30 archive](http://www.timeseriesclassification.com/Downloads/Archives/Multivariate2018_arff.zip)

## Usage
Install Pytorch and the necessary dependencies.

```
pip install -r requirements.txt
```

To train a TempoCL model on a dataset, run

```bash
python main.py --archive UEA --dataset ArticularyWordRecognition --noise_type symmetric --label_noise_rate 0.2
```

## Citation
If you use this code for your research, please cite our paper:
```bash
@article{zhou2026dualsimnet,
  title={DualSimNet: Learning With Time Series Noisy Labels Via Intra-and Inter-Class Similarity},
  author={Zhou, Yujue and Yang, Kaixiang and Yang, Shuanghua and Liu, Jiarong},
  journal={IEEE Transactions on Big Data},
  year={2026},
  publisher={IEEE}
}
```
