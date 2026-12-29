from models.drsrm import DiffRSRM
from models.eql import EQL
from models.diffeql import DiffEQL
from models.gp import GP
from models.mcts import MCTS
from models.dmcts import DiffMCTS
from models.dgp import DiffGP
from models.imcts import IMCTS
from models.dimcts import DiffIMCTS
from models.rsrm import RSRM


def get_model(args, train_data, train_target):
    if args.model_name == 'DiffMCTS':
        model = DiffMCTS(args)
    elif args.model_name == 'MCTS':
        model = MCTS(args)
    elif args.model_name == 'DiffGP':
        model = DiffGP(args)
    elif args.model_name == 'GP':
        model = GP(args)
    elif args.model_name == 'DiffIMCTS':
        model = DiffIMCTS(args)
    elif args.model_name == 'IMCTS':
        model = IMCTS(args)
    elif args.model_name == 'DiffRSRM':
        model = DiffRSRM(args)
    elif args.model_name == 'RSRM':
        model = RSRM(args)
    elif args.model_name == 'DiffEQL':
        model = DiffEQL(args)
    elif args.model_name == 'EQL':
        model = EQL(args)

    model.init_models(train_data, train_target)

    return model

