import argparse
import time

from utils.dataset_utils import load_dataset
from utils.model_utils import get_model
from utils.utils import set_seed, evaluate_model


def main():
    parser = argparse.ArgumentParser()

    # basic config
    parser.add_argument('--model_name', type=str, default="DiffMCTS",
                        help='model to run: DiffMCTS, MCTS, DiffGP, GP, DiffIMCTS, IMCTS, DiffRSRM, RSRM, DiffEQL, EQL')
    parser.add_argument('--dataset', default='nguyen_std', type=str, help='dataset group name')
    parser.add_argument('--data_dir', type=str, default='../../data/SR_datasets/nguyen_std',
                        help='folder holding the dataset files')
    parser.add_argument('--dataset_id', type=str, default='Nguyen-1', help='dataset id, e.g. Nguyen-1')
    parser.add_argument('--variables', type=str, default=["x0"], help='input variable names')
    parser.add_argument('--binary', type=str, default=['add', 'sub', 'mul', 'div', 'pow'],
                        help='binary operator candidates')
    parser.add_argument('--unary', type=str, default=['sqrt', 'log', 'sin', 'cos', 'square'],
                        help='unary operator candidates')
    parser.add_argument('--max_params', type=int, default=2, help='max number of learnable constants')
    parser.add_argument('--const_range', type=float, nargs=2, default=[-1.0, 1.0], help='initial range of constants')
    parser.add_argument('--max_len', type=int, default=30, help='max expression length (tokens)')
    parser.add_argument('--eta', type=float, default=0.999, help='complexity discount factor in reward')
    parser.add_argument('--device', type=str, default='cuda:0', help='run device')
    parser.add_argument('--dtype', type=str, default='float32', help='tensor dtype')
    parser.add_argument('--random_seed', type=int, default=2026, help='random seed')

    # MCTS family
    parser.add_argument('--n_playout', type=int, default=128, help='parallel rollouts per iteration')
    parser.add_argument('--d_playout', type=int, default=3, help='rollout depth before leaf filling')
    parser.add_argument('--c', type=float, default=1.41, help='UCT exploration constant')
    parser.add_argument('--uct_weight', type=float, default=1.0, help='weight of UCT bias in scoring')
    parser.add_argument('--leftmost_only', type=int, default=True, help='only fill the leftmost empty slot')
    parser.add_argument('--ext_c', type=float, default=4.0, help='UCB-extreme constant')
    parser.add_argument('--gamma', type=float, default=0.5, help='UCB-extreme exponent')
    parser.add_argument('--queue_size', type=int, default=500, help='capacity of node trajectory queue')
    parser.add_argument('--gp_rate', type=float, default=0.2, help='state-jump probability')
    parser.add_argument('--mutation_rate', type=float, default=0.1, help='mutation probability during a jump')
    parser.add_argument('--exploration_rate', type=float, default=0.2, help='random-child probability')
    parser.add_argument('--max_depth', type=int, default=6, help='max expression tree depth')
    parser.add_argument('--full_rollout', type=int, default=1,
                        help='1: rollout to full expression, 0: d_playout then leaves')
    parser.add_argument('--n_search', type=int, default=1, help='searches per forward (0: use n_playout)')

    # differentiable models
    parser.add_argument('--lr', type=float, default=0.001, help='learning rate')
    parser.add_argument('--grad_clip', type=float, default=1.0, help='gradient clipping norm')
    parser.add_argument('--tau', type=float, default=1.0, help='Gumbel-softmax temperature')
    parser.add_argument('--d_model', type=int, default=32, help='policy network hidden size')
    parser.add_argument('--n_layers', type=int, default=2, help='policy network layers')
    parser.add_argument('--n_heads', type=int, default=4, help='policy network attention heads')

    # constant fitting / loss / decoding
    parser.add_argument('--const_fit_steps', type=int, default=10, help='steps to fit constants')
    parser.add_argument('--use_viol_pen', type=bool, default=True, help='enable pow-constraint penalty')
    parser.add_argument('--viol_pen', type=float, default=5.0, help='weight of pow-constraint penalty')
    parser.add_argument('--topk', type=int, default=8, help='top-k losses used for aggregation')
    parser.add_argument('--affine', type=int, default=1, help='apply affine correction')
    parser.add_argument('--use_sample_batch', type=bool, default=True, help='use mini-batch for gradient path')
    parser.add_argument('--fit_batch', type=int, default=2048, help='mini-batch size for constant fitting')
    parser.add_argument('--eval_mem', type=float, default=5e7, help='memory budget for chunked evaluation')

    # GP config
    parser.add_argument('--population_size', type=int, default=100, help='GP population size')
    parser.add_argument('--elitism_k', type=int, default=10, help='number of elites kept')
    parser.add_argument('--tournament_size', type=int, default=20, help='tournament size')
    parser.add_argument('--p_crossover', type=float, default=0.9, help='crossover probability')
    parser.add_argument('--p_subtree_mutation', type=float, default=0.01, help='subtree mutation probability')
    parser.add_argument('--p_hoist_mutation', type=float, default=0.01, help='hoist mutation probability')
    parser.add_argument('--p_point_mutation', type=float, default=0.01, help='point mutation probability')
    parser.add_argument('--p_point_replace', type=float, default=0.05, help='point replacement probability')
    parser.add_argument('--bfgs_prob', type=float, default=0.1, help='probability to fit child constants with BFGS')
    parser.add_argument('--bfgs_iter', type=int, default=50, help='BFGS iterations')
    parser.add_argument('--depth_range', type=int, nargs=2, default=[2, 6], help='random tree depth range')
    parser.add_argument('--full_prob', type=float, default=0.5, help='probability to build full random tree')
    parser.add_argument('--fit_weight', type=float, default=1.0, help='fitness-rank bias weight (diff GP)')
    parser.add_argument('--node_weight', type=float, default=0.5, help='node-prior bias weight (diff GP)')

    # other config
    parser.add_argument('--reward_type', choices=['r2_complexity'], default='r2_complexity', help='reward definition')
    parser.add_argument('--pool_gx2', type=int, default=0, help='toggle gx^2 pooling (unused)')
    parser.add_argument('--pow_leaf_exp', type=int, default=1, help='1: pow exponent must be a leaf')
    parser.add_argument('--start_it', default=1, type=int, help='start iteration (unused)')
    parser.add_argument('--c_eps_start', default=0.3, type=int, help='start epsilon value (unused)')
    parser.add_argument('--c_eps_end', default=0.05, type=int, help='end epsilon value (unused)')
    parser.add_argument('--stop_r2', type=float, default=0.999999, help='early stop threshold on R2')
    parser.add_argument('--n_iter', type=int, default=300, help='max number of iterations')

    args = parser.parse_args()

    set_seed(args.random_seed)

    train_data, train_target, test_data, test_target = load_dataset(args)
    model = get_model(args, train_data, train_target)

    time_spend_list = []
    for it in range(1, args.n_iter + 1):
        time_start = time.time()
        loss, best_r2, best_eqtree = model(train_data, train_target)
        time_spend = time.time() - time_start
        time_spend_list.append(time_spend)

        print("Iter=%d | time=%.3f | loss=%.4f | best_r2=%.5f" % (it, time_spend, float(loss), best_r2))
        if best_r2 >= args.stop_r2:
            break

    model.refine_constants(train_data, train_target)

    sum_time_spend = sum(time_spend_list)
    r2, acc01 = evaluate_model(model, test_data, test_target)
    print("best:", model.eqtree, "| Time =", sum_time_spend, "| R2 =", r2, "| Acc0.1 =", acc01)


if __name__ == "__main__":
    main()


