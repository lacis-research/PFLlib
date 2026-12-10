#!/usr/bin/env python
import copy
import math
import torch
import argparse
import os
import time
import random
import sys
import json
from pathlib import Path
from flcore.trainmodel.mininet_models import MininetCNN
from flcore.trainmodel.vgg import VGG11, VGG16
import warnings
import numpy as np
import torchvision
import logging

from flcore.servers.serveravg import FedAvg
from flcore.servers.serverfedsc import FedSC
from flcore.servers.serverfedload import FedLoad, ComparisonFedAvg
from flcore.servers.serverherafl import HERAFL
from flcore.servers.serverprofiledavg import ProfiledFedAvg
from flcore.servers.serverpFedMe import pFedMe
from flcore.servers.serverperavg import PerAvg
from flcore.servers.serverprox import FedProx
from flcore.servers.serverfomo import FedFomo
from flcore.servers.serveramp import FedAMP
from flcore.servers.servermtl import FedMTL
from flcore.servers.serverlocal import Local
from flcore.servers.serverper import FedPer
from flcore.servers.serverapfl import APFL
from flcore.servers.serverditto import Ditto
from flcore.servers.serverrep import FedRep
from flcore.servers.serverphp import FedPHP
from flcore.servers.serverbn import FedBN
from flcore.servers.serverrod import FedROD
from flcore.servers.serverproto import FedProto
from flcore.servers.serverdyn import FedDyn
from flcore.servers.servermoon import MOON
from flcore.servers.serverbabu import FedBABU
from flcore.servers.serverapple import APPLE
from flcore.servers.servergen import FedGen
from flcore.servers.serverscaffold import SCAFFOLD
from flcore.servers.serverfd import FD
from flcore.servers.serverala import FedALA
from flcore.servers.serverpac import FedPAC
from flcore.servers.serverlg import LG_FedAvg
from flcore.servers.servergc import FedGC
from flcore.servers.serverfml import FML
from flcore.servers.serverkd import FedKD
from flcore.servers.serverpcl import FedPCL
from flcore.servers.servercp import FedCP
from flcore.servers.servergpfl import GPFL
from flcore.servers.serverntd import FedNTD
from flcore.servers.servergh import FedGH
from flcore.servers.serverdbe import FedDBE
from flcore.servers.servercac import FedCAC
from flcore.servers.serverda import PFL_DA
from flcore.servers.serverlc import FedLC
from flcore.servers.serveras import FedAS
from flcore.servers.servercross import FedCross

from flcore.trainmodel.models import *

from flcore.trainmodel.bilstm import *
from flcore.trainmodel.resnet import *
from flcore.trainmodel.alexnet import *
from flcore.trainmodel.mobilenet_v2 import *
from flcore.trainmodel.transformer import *

from utils.result_utils import average_data
from utils.mem_utils import MemReporter

logger = logging.getLogger()
logger.setLevel(logging.ERROR)

warnings.simplefilter("ignore")
torch.manual_seed(0)


def run(args):

    time_list = []
    reporter = MemReporter()
    model_str = args.model

    for i in range(args.prev, args.times):
        print(f"\n============= Running time: {i}th =============")
        print("Creating server and clients ...")
        start = time.time()

        if args.aligned_comparison or args.algorithm in ('FedLoad', 'HERAFL', 'FedSC'):
            torch.manual_seed(args.policy_seed + i)
            np.random.seed(args.policy_seed + i)
            random.seed(args.policy_seed + i)
        # Generate args.model
        if model_str in ('VGG11', 'VGG16'):
            args.model = {'VGG11': VGG11, 'VGG16': VGG16}[model_str](args.num_classes).to(args.device)
        elif model_str == "MininetCNN":
            config = Path('../dataset') / args.dataset / 'config.json'
            dataset_name = json.loads(config.read_text()).get('dataset', args.dataset) if config.exists() else args.dataset
            args.model = MininetCNN(dataset_name, args.num_classes).to(args.device)
        elif model_str == "MLR": # convex
            if "MNIST" in args.dataset:
                args.model = Mclr_Logistic(1*28*28, num_classes=args.num_classes).to(args.device)
            elif "Cifar10" in args.dataset:
                args.model = Mclr_Logistic(3*32*32, num_classes=args.num_classes).to(args.device)
            else:
                args.model = Mclr_Logistic(60, num_classes=args.num_classes).to(args.device)

        elif model_str == "CNN": # non-convex
            if "MNIST" in args.dataset:
                args.model = FedAvgCNN(in_features=1, num_classes=args.num_classes, dim=1024).to(args.device)
            elif "Cifar10" in args.dataset:
                args.model = FedAvgCNN(in_features=3, num_classes=args.num_classes, dim=1600).to(args.device)
            elif "Omniglot" in args.dataset:
                args.model = FedAvgCNN(in_features=1, num_classes=args.num_classes, dim=33856).to(args.device)
                # args.model = CifarNet(num_classes=args.num_classes).to(args.device)
            elif "Digit5" in args.dataset:
                args.model = Digit5CNN().to(args.device)
            else:
                args.model = FedAvgCNN(in_features=3, num_classes=args.num_classes, dim=10816).to(args.device)

        elif model_str == "DNN": # non-convex
            if "MNIST" in args.dataset:
                args.model = DNN(1*28*28, 100, num_classes=args.num_classes).to(args.device)
            elif "Cifar10" in args.dataset:
                args.model = DNN(3*32*32, 100, num_classes=args.num_classes).to(args.device)
            else:
                args.model = DNN(60, 20, num_classes=args.num_classes).to(args.device)
        
        elif model_str == "ResNet18":
            args.model = torchvision.models.resnet18(pretrained=False, num_classes=args.num_classes).to(args.device)
            
            # args.model = torchvision.models.resnet18(pretrained=True).to(args.device)
            # feature_dim = list(args.model.fc.parameters())[0].shape[1]
            # args.model.fc = nn.Linear(feature_dim, args.num_classes).to(args.device)
            
            # args.model = resnet18(num_classes=args.num_classes, has_bn=True, bn_block_num=4).to(args.device)
        
        elif model_str == "ResNet10":
            args.model = resnet10(num_classes=args.num_classes, cifar_stem=args.algorithm == "FedSC" or getattr(args, "fedsc_protocol", False)).to(args.device)
        
        elif model_str == "ResNet34":
            args.model = torchvision.models.resnet34(pretrained=False, num_classes=args.num_classes).to(args.device)

        elif model_str == "AlexNet":
            args.model = alexnet(pretrained=False, num_classes=args.num_classes).to(args.device)
            
            # args.model = alexnet(pretrained=True).to(args.device)
            # feature_dim = list(args.model.fc.parameters())[0].shape[1]
            # args.model.fc = nn.Linear(feature_dim, args.num_classes).to(args.device)
            
        elif model_str == "GoogleNet":
            args.model = torchvision.models.googlenet(pretrained=False, aux_logits=False, 
                                                      num_classes=args.num_classes).to(args.device)
            
            # args.model = torchvision.models.googlenet(pretrained=True, aux_logits=False).to(args.device)
            # feature_dim = list(args.model.fc.parameters())[0].shape[1]
            # args.model.fc = nn.Linear(feature_dim, args.num_classes).to(args.device)

        elif model_str == "MobileNet":
            args.model = mobilenet_v2(pretrained=False, num_classes=args.num_classes).to(args.device)
            
            # args.model = mobilenet_v2(pretrained=True).to(args.device)
            # feature_dim = list(args.model.fc.parameters())[0].shape[1]
            # args.model.fc = nn.Linear(feature_dim, args.num_classes).to(args.device)
            
        elif model_str == "LSTM":
            args.model = LSTMNet(hidden_dim=args.feature_dim, vocab_size=args.vocab_size, num_classes=args.num_classes).to(args.device)

        elif model_str == "BiLSTM":
            args.model = BiLSTM_TextClassification(input_size=args.vocab_size, hidden_size=args.feature_dim, 
                                                   output_size=args.num_classes, num_layers=1, 
                                                   embedding_dropout=0, lstm_dropout=0, attention_dropout=0, 
                                                   embedding_length=args.feature_dim).to(args.device)

        elif model_str == "fastText":
            args.model = fastText(hidden_dim=args.feature_dim, vocab_size=args.vocab_size, num_classes=args.num_classes).to(args.device)

        elif model_str == "TextCNN":
            args.model = TextCNN(hidden_dim=args.feature_dim, max_len=args.max_len, vocab_size=args.vocab_size, 
                                 num_classes=args.num_classes).to(args.device)

        elif model_str == "Transformer":
            args.model = TransformerModel(ntoken=args.vocab_size, d_model=args.feature_dim, nhead=8, nlayers=2, 
                                          num_classes=args.num_classes, max_len=args.max_len).to(args.device)
        
        elif model_str == "AmazonMLP":
            args.model = AmazonMLP().to(args.device)

        elif model_str == "HARCNN":
            if args.dataset == 'HAR':
                args.model = HARCNN(9, dim_hidden=1664, num_classes=args.num_classes, conv_kernel_size=(1, 9), 
                                    pool_kernel_size=(1, 2)).to(args.device)
            elif args.dataset == 'PAMAP2':
                args.model = HARCNN(9, dim_hidden=3712, num_classes=args.num_classes, conv_kernel_size=(1, 9), 
                                    pool_kernel_size=(1, 2)).to(args.device)

        else:
            raise NotImplementedError

        print(args.model)

        # select algorithm
        if args.algorithm == "FedAvg":
            if hasattr(args.model, 'fc') and not args.aligned_comparison:
                args.head = copy.deepcopy(args.model.fc)
                args.model.fc = nn.Identity()
                args.model = BaseHeadSplit(args.model, args.head)
            server = ComparisonFedAvg(args, i) if args.aligned_comparison else (ProfiledFedAvg(args, i) if args.record_resources else FedAvg(args, i))

        elif args.algorithm == "FedSC":
            server = FedSC(args, i)

        elif args.algorithm == "FedLoad":
            server = FedLoad(args, i)

        elif args.algorithm == "HERAFL":
            server = HERAFL(args, i)

        elif args.algorithm == "Local":
            server = Local(args, i)

        elif args.algorithm == "FedMTL":
            server = FedMTL(args, i)

        elif args.algorithm == "PerAvg":
            server = PerAvg(args, i)

        elif args.algorithm == "pFedMe":
            server = pFedMe(args, i)

        elif args.algorithm == "FedProx":
            server = FedProx(args, i)

        elif args.algorithm == "FedFomo":
            server = FedFomo(args, i)

        elif args.algorithm == "FedAMP":
            server = FedAMP(args, i)

        elif args.algorithm == "APFL":
            server = APFL(args, i)

        elif args.algorithm == "FedPer":
            args.head = copy.deepcopy(args.model.fc)
            args.model.fc = nn.Identity()
            args.model = BaseHeadSplit(args.model, args.head)
            server = FedPer(args, i)

        elif args.algorithm == "Ditto":
            server = Ditto(args, i)

        elif args.algorithm == "FedRep":
            args.head = copy.deepcopy(args.model.fc)
            args.model.fc = nn.Identity()
            args.model = BaseHeadSplit(args.model, args.head)
            server = FedRep(args, i)

        elif args.algorithm == "FedPHP":
            args.head = copy.deepcopy(args.model.fc)
            args.model.fc = nn.Identity()
            args.model = BaseHeadSplit(args.model, args.head)
            server = FedPHP(args, i)

        elif args.algorithm == "FedBN":
            server = FedBN(args, i)

        elif args.algorithm == "FedROD":
            args.head = copy.deepcopy(args.model.fc)
            args.model.fc = nn.Identity()
            args.model = BaseHeadSplit(args.model, args.head)
            server = FedROD(args, i)

        elif args.algorithm == "FedProto":
            args.head = copy.deepcopy(args.model.fc)
            args.model.fc = nn.Identity()
            args.model = BaseHeadSplit(args.model, args.head)
            server = FedProto(args, i)

        elif args.algorithm == "FedDyn":
            server = FedDyn(args, i)

        elif args.algorithm == "MOON":
            args.head = copy.deepcopy(args.model.fc)
            args.model.fc = nn.Identity()
            args.model = BaseHeadSplit(args.model, args.head)
            server = MOON(args, i)

        elif args.algorithm == "FedBABU":
            args.head = copy.deepcopy(args.model.fc)
            args.model.fc = nn.Identity()
            args.model = BaseHeadSplit(args.model, args.head)
            server = FedBABU(args, i)

        elif args.algorithm == "APPLE":
            server = APPLE(args, i)

        elif args.algorithm == "FedGen":
            args.head = copy.deepcopy(args.model.fc)
            args.model.fc = nn.Identity()
            args.model = BaseHeadSplit(args.model, args.head)
            server = FedGen(args, i)

        elif args.algorithm == "SCAFFOLD":
            server = SCAFFOLD(args, i)

        elif args.algorithm == "FD":
            server = FD(args, i)

        elif args.algorithm == "FedALA":
            server = FedALA(args, i)

        elif args.algorithm == "FedPAC":
            args.head = copy.deepcopy(args.model.fc)
            args.model.fc = nn.Identity()
            args.model = BaseHeadSplit(args.model, args.head)
            server = FedPAC(args, i)

        elif args.algorithm == "LG-FedAvg":
            args.head = copy.deepcopy(args.model.fc)
            args.model.fc = nn.Identity()
            args.model = BaseHeadSplit(args.model, args.head)
            server = LG_FedAvg(args, i)

        elif args.algorithm == "FedGC":
            args.head = copy.deepcopy(args.model.fc)
            args.model.fc = nn.Identity()
            args.model = BaseHeadSplit(args.model, args.head)
            server = FedGC(args, i)

        elif args.algorithm == "FML":
            server = FML(args, i)

        elif args.algorithm == "FedKD":
            args.head = copy.deepcopy(args.model.fc)
            args.model.fc = nn.Identity()
            args.model = BaseHeadSplit(args.model, args.head)
            server = FedKD(args, i)

        elif args.algorithm == "FedPCL":
            args.model.fc = nn.Identity()
            server = FedPCL(args, i)

        elif args.algorithm == "FedCP":
            args.head = copy.deepcopy(args.model.fc)
            args.model.fc = nn.Identity()
            args.model = BaseHeadSplit(args.model, args.head)
            server = FedCP(args, i)

        elif args.algorithm == "GPFL":
            args.head = copy.deepcopy(args.model.fc)
            args.model.fc = nn.Identity()
            args.model = BaseHeadSplit(args.model, args.head)
            server = GPFL(args, i)

        elif args.algorithm == "FedNTD":
            server = FedNTD(args, i)

        elif args.algorithm == "FedGH":
            args.head = copy.deepcopy(args.model.fc)
            args.model.fc = nn.Identity()
            args.model = BaseHeadSplit(args.model, args.head)
            server = FedGH(args, i)

        elif args.algorithm == "FedDBE":
            args.head = copy.deepcopy(args.model.fc)
            args.model.fc = nn.Identity()
            args.model = BaseHeadSplit(args.model, args.head)
            server = FedDBE(args, i)

        elif args.algorithm == 'FedCAC':
            server = FedCAC(args, i)

        elif args.algorithm == 'PFL-DA':
            args.head = copy.deepcopy(args.model.fc)
            args.model.fc = nn.Identity()
            args.model = BaseHeadSplit(args.model, args.head)
            server = PFL_DA(args, i)

        elif args.algorithm == 'FedLC':
            args.head = copy.deepcopy(args.model.fc)
            args.model.fc = nn.Identity()
            args.model = BaseHeadSplit(args.model, args.head)
            server = FedLC(args, i)

        elif args.algorithm == 'FedAS':

            args.head = copy.deepcopy(args.model.fc)
            args.model.fc = nn.Identity()
            args.model = BaseHeadSplit(args.model, args.head)
            server = FedAS(args, i)
            
        elif args.algorithm == "FedCross":
            server = FedCross(args, i)

        else:
            raise NotImplementedError

        server.train()
        if args.fedsc_plot_samples and args.algorithm in ('FedAvg', 'FedLoad', 'HERAFL'):
            if callable(getattr(server.global_model, 'forward_with_features', None)):
                from flcore.heterogeneity.fedsc_diagnostics import save_embeddings
                from flcore.heterogeneity.results import result_directory
                save_embeddings(server, result_directory(server) / 'embeddings.npz', args.fedsc_plot_samples)
            else:
                print(f'Embeddings indisponíveis para o modelo global de {args.algorithm}.')

        time_list.append(time.time()-start)

    print(f"\nAverage time cost: {round(np.average(time_list), 2)}s.")
    

    # Global average
    average_data(dataset=args.dataset, algorithm=args.algorithm, goal=args.goal, times=args.times)

    print("All done!")

    reporter.report()


if __name__ == "__main__":
    total_start = time.time()

    parser = argparse.ArgumentParser()
    # general
    parser.add_argument('-go', "--goal", type=str, default="test", 
                        help="The goal for this experiment")
    parser.add_argument('-dev', "--device", type=str, default="cuda",
                        choices=["cpu", "cuda"])
    parser.add_argument('-did', "--device_id", type=str, default="0")
    parser.add_argument('-data', "--dataset", type=str, default="MNIST")
    parser.add_argument('-ncl', "--num_classes", type=int, default=10)
    parser.add_argument('-m', "--model", type=str, default="CNN")
    parser.add_argument('-lbs', "--batch_size", type=int, default=10)
    parser.add_argument('-lr', "--local_learning_rate", type=float, default=0.005,
                        help="Local learning rate")
    parser.add_argument('-ld', "--learning_rate_decay", type=bool, default=False)
    parser.add_argument('-ldg', "--learning_rate_decay_gamma", type=float, default=0.99)
    parser.add_argument('-gr', "--global_rounds", type=int, default=2000)
    parser.add_argument('-tc', "--top_cnt", type=int, default=100, 
                        help="For auto_break")
    parser.add_argument('-ls', "--local_epochs", type=int, default=1, 
                        help="Multiple update steps in one local epoch.")
    parser.add_argument('-algo', "--algorithm", type=str, default="FedAvg")
    parser.add_argument('-jr', "--join_ratio", type=float, default=1.0,
                        help="Ratio of clients per round")
    parser.add_argument('-rjr', "--random_join_ratio", type=bool, default=False,
                        help="Random ratio of clients per round")
    parser.add_argument('-nc', "--num_clients", type=int, default=20,
                        help="Total number of clients")
    parser.add_argument('-pv', "--prev", type=int, default=0,
                        help="Previous Running times")
    parser.add_argument('-t', "--times", type=int, default=1,
                        help="Running times")
    parser.add_argument('-eg', "--eval_gap", type=int, default=1,
                        help="Rounds gap for evaluation")
    parser.add_argument('-sfn', "--save_folder_name", type=str, default='items')
    parser.add_argument('-ab', "--auto_break", type=bool, default=False)
    parser.add_argument('-dlg', "--dlg_eval", type=bool, default=False)
    parser.add_argument('-dlgg', "--dlg_gap", type=int, default=100)
    parser.add_argument('-bnpc', "--batch_num_per_client", type=int, default=2)
    parser.add_argument('-nnc', "--num_new_clients", type=int, default=0)
    parser.add_argument('-ften', "--fine_tuning_epoch_new", type=int, default=0)
    parser.add_argument('-fd', "--feature_dim", type=int, default=512)
    parser.add_argument('-vs', "--vocab_size", type=int, default=80, 
                        help="Set this for text tasks. 80 for Shakespeare. 32000 for AG_News and SogouNews.")
    parser.add_argument('-ml', "--max_len", type=int, default=200)
    parser.add_argument('-fs', "--few_shot", type=int, default=0)
    # practical
    parser.add_argument('-cdr', "--client_drop_rate", type=float, default=0.0,
                        help="Rate for clients that train but drop out")
    parser.add_argument('-tsr', "--train_slow_rate", type=float, default=0.0,
                        help="The rate for slow clients when training locally")
    parser.add_argument('-ssr', "--send_slow_rate", type=float, default=0.0,
                        help="The rate for slow clients when sending global model")
    parser.add_argument('-ts', "--time_select", type=bool, default=False,
                        help="Whether to group and select clients at each round according to time cost")
    parser.add_argument('-tth', "--time_threthold", type=float, default=10000,
                        help="The threthold for droping slow clients")
    # pFedMe / PerAvg / FedProx / FedAMP / FedPHP / GPFL / FedCAC
    parser.add_argument('-bt', "--beta", type=float, default=0.0)
    parser.add_argument('-lam', "--lamda", type=float, default=1.0,
                        help="Regularization weight")
    parser.add_argument('-mu', "--mu", type=float, default=0.0)
    parser.add_argument('-K', "--K", type=int, default=5,
                        help="Number of personalized training steps for pFedMe")
    parser.add_argument('-lrp', "--p_learning_rate", type=float, default=0.01,
                        help="personalized learning rate to caculate theta aproximately using K steps")
    # FedFomo
    parser.add_argument('-M', "--M", type=int, default=5,
                        help="Server only sends M client models to one client at each round")
    # FedMTL
    parser.add_argument('-itk', "--itk", type=int, default=4000,
                        help="The iterations for solving quadratic subproblems")
    # FedAMP
    parser.add_argument('-alk', "--alphaK", type=float, default=1.0, 
                        help="lambda/sqrt(GLOABL-ITRATION) according to the paper")
    parser.add_argument('-sg', "--sigma", type=float, default=1.0)
    # APFL / FedCross
    parser.add_argument('-al', "--alpha", type=float, default=1.0)
    # Ditto / FedRep
    parser.add_argument('-pls', "--plocal_epochs", type=int, default=1)
    # MOON / FedCAC / FedLC
    parser.add_argument('-tau', "--tau", type=float, default=1.0)
    # FedBABU
    parser.add_argument('-fte', "--fine_tuning_epochs", type=int, default=10)
    # APPLE
    parser.add_argument('-dlr', "--dr_learning_rate", type=float, default=0.0)
    parser.add_argument('-L', "--L", type=float, default=1.0)
    # FedGen
    parser.add_argument('-nd', "--noise_dim", type=int, default=512)
    parser.add_argument('-glr', "--generator_learning_rate", type=float, default=0.005)
    parser.add_argument('-hd', "--hidden_dim", type=int, default=512)
    parser.add_argument('-se', "--server_epochs", type=int, default=1000)
    parser.add_argument('-lf', "--localize_feature_extractor", type=bool, default=False)
    # SCAFFOLD / FedGH
    parser.add_argument('-slr', "--server_learning_rate", type=float, default=1.0)
    # FedALA
    parser.add_argument('-et', "--eta", type=float, default=1.0)
    parser.add_argument('-s', "--rand_percent", type=int, default=80)
    parser.add_argument('-p', "--layer_idx", type=int, default=2,
                        help="More fine-graind than its original paper.")
    # FedKD
    parser.add_argument('-mlr', "--mentee_learning_rate", type=float, default=0.005)
    parser.add_argument('-Ts', "--T_start", type=float, default=0.95)
    parser.add_argument('-Te', "--T_end", type=float, default=0.98)
    # FedDBE
    parser.add_argument('-mo', "--momentum", type=float, default=0.1)
    parser.add_argument('-klw', "--kl_weight", type=float, default=0.0)

    # FedCross
    parser.add_argument('-fsb', "--first_stage_bound", type=int, default=0)
    parser.add_argument('-ca', "--fedcross_alpha", type=float, default=0.99)
    parser.add_argument('-cmss', "--collaberative_model_select_strategy", type=int, default=1)


    parser.add_argument('--hera-semantic', action='store_true')
    parser.add_argument('--hera-semantic-policy', choices=['linucb', 'heuristic', 'legacy'], default='linucb')
    parser.add_argument('--hera-communication', choices=['parameters', 'prototypes'], default='parameters')
    parser.add_argument('--hera-prototype-kind', choices=['simple', 'relational'], default='relational')
    parser.add_argument('--hera-prototype-policy', choices=['resources', 'semantic'], default='resources')
    parser.add_argument('--hera-align-weight', type=float, default=1.)
    parser.add_argument('--hera-global-align-weight', type=float, default=0., help='Normalized prototype alignment weight with parameter aggregation; requires --hera-semantic. Zero disables regularization.')
    parser.add_argument('--hera-local-only', action='store_true', help='Independent client bandits and no learning communication after initialization.')
    parser.add_argument('--hera-checkpoint-every', type=int, default=0, help='Prototype checkpoint interval; 0 disables periodic saves. Removed after successful export unless --hera-keep-checkpoints.')
    parser.add_argument('--hera-keep-checkpoints', action='store_true', help='Keep periodic checkpoints and save a final checkpoint after export; otherwise remove training state after metrics/plots are saved.')
    parser.add_argument('--hera-client-storage', choices=['disk', 'memory'], default='memory', help='Keep prototype client states in CPU RAM; use disk to offload inactive clients.')
    parser.add_argument('--hera-state-dir', help='Parent directory for temporary client states; defaults to workspace tmp/.')
    parser.add_argument('--hera-resume', help='Trusted local prototype checkpoint directory.')
    parser.add_argument('--hera-semantic-features', default='H,U,D,Q')
    parser.add_argument('--hera-semantic-max-age', type=int, default=5)
    parser.add_argument('--hera-semantic-warmup-rounds', type=int, default=1)
    parser.add_argument('--hera-semantic-reward-weight', type=float, default=0.)
    parser.add_argument('--hera-semantic-reward-time-scale', type=float, default=60.)
    parser.add_argument('--hera-rpcl-weight', type=float, default=None, help='Default 1 for relational prototypes, 0 otherwise.')
    parser.add_argument('--hera-cpdr-weight', type=float, default=None, help='Default 1 for relational prototypes, 0 otherwise.')
    parser.add_argument('--hera-semantic-temperature', type=float, default=.05)
    parser.add_argument('--hera-semantic-neighbors', type=int, default=1)
    parser.add_argument('--hera-heuristic-weight', type=float, default=.6)
    parser.add_argument('--hera-heuristic-cost-weight', type=float, default=.1)
    parser.add_argument('--hera-semantic-memory-limit', type=float, help='Estimated parameter/gradient/SGD bytes limit (not peak memory).')
    parser.add_argument('--hera-semantic-time-limit', type=float, help='Predicted client seconds limit; timeout still applies.')
    parser.add_argument('--hera-semantic-shuffle', action='store_true')
    parser.add_argument('--reward-validation-fraction', type=float, default=0., help='Held-out fraction of native training data for reward in the aligned protocol.')
    parser.add_argument('--detailed-evaluation', action='store_true')
    parser.add_argument('--experiment-id', default='default')
    parser.add_argument('--pruning-arms', type=float, nargs='+', default=np.linspace(0.0625, 1.0, 20).tolist(),
                        help='FedLoad/HERAFL hidden channel/neuron retention ratios (0, 1].')
    parser.add_argument('--record-resources', action='store_true',
                        help='Log FedAvg client accuracy and estimated resources alongside HDF5 results.')
    parser.add_argument('--bandit-alpha', type=float, default=1.0)
    parser.add_argument('--bandit-beta', type=float, default=0.75)
    parser.add_argument('--resource-preset', choices=['mininet', 'paper'], default='mininet')
    parser.add_argument('--fedsc-protocol', action='store_true',
                        help='Run FedLoad with the FedSC comparison protocol.')
    parser.add_argument('--fedsc-plot-samples', '--plot-samples', type=int, default=0,
                        help='Approximate test sample budget for exporting FedSC embeddings.')
    parser.add_argument('--fedsc-landscape-points', type=int, default=0,
                        help='Grid resolution for exporting loss landscapes in rounds 1 and 2.')
    parser.add_argument('--fedsc-neighbors', type=int, default=2)
    parser.add_argument('--fedsc-temperature', type=float, default=0.05)
    parser.add_argument('--fedsc-cpdr-weight', type=float, default=1.0,
                        help='Multiplier for the FedSC CPDR loss (0 disables CPDR).')
    parser.add_argument('--fedsc-momentum', type=float, default=0.9)
    parser.add_argument('--fedsc-weight-decay', type=float, default=1e-5)
    parser.add_argument('--fedsc-no-semantics', action='store_true',
                        help='Run a FedAvg control with the same FedSC training and evaluation setup.')
    parser.add_argument('--policy-seed', type=int, default=42)
    parser.add_argument('--reward-weights', type=float, nargs=3, default=[0.75, 0.05, 0.2],
                        metavar=('ACCURACY', 'ENERGY', 'TIME'))
    parser.add_argument('--client-profiles', type=str, default=None,
                        help='JSON resource profiles for FedLoad/HERAFL and FedAvg with --record-resources.')
    parser.add_argument('--wait-for-all', action='store_true',
                        help='Wait for all selected updates; disable deadlines, time filtering and simulated dropout. Enables aligned comparison.')
    parser.add_argument('--aligned-comparison', action='store_true',
                        help='Use a common synchronous lifecycle, profiles and participant schedule for FedAvg/FedLoad/HERAFL.')
    parser.add_argument('--pruning-round-timeout', type=float, default=None,
                        help='Modeled per-client deadline in seconds (default: 180); fixed in aligned comparison mode.')
    parser.add_argument('--bandit-alpha-strategy', choices=['binary', 'proportional'], default='binary')
    parser.add_argument('--scenario', choices=['iid', 'non-iid'], default='iid')
    parser.add_argument('--reference-training', action='store_true', help='Use the Mininet optimizer with MininetCNN.')
    args = parser.parse_args()
    relational = args.hera_communication == 'prototypes' and args.hera_prototype_kind == 'relational'
    for key in ('hera_rpcl_weight', 'hera_cpdr_weight'):
        if getattr(args, key) is None:
            setattr(args, key, 1. if relational else 0.)
    if args.wait_for_all:
        args.aligned_comparison = True
    args.model = {'vgg11': 'VGG11', 'vgg16': 'VGG16'}.get(args.model.lower(), args.model)
    if args.model == 'MininetCNN':
        args.reference_training = True
    args.algorithm = {'fedload': 'FedLoad', 'herafl': 'HERAFL', 'hera-fl': 'HERAFL',
                      'hera_fl': 'HERAFL', 'fedsc': 'FedSC'}.get(args.algorithm.lower(), args.algorithm)

    if args.fedsc_protocol and args.algorithm != 'FedLoad':
        parser.error('--fedsc-protocol requires FedLoad.')
    if args.fedsc_protocol:
        args.wait_for_all = args.aligned_comparison = True

    if args.fedsc_plot_samples < 0:
        parser.error('--fedsc-plot-samples must be nonnegative.')
    if args.algorithm == 'FedSC' or args.fedsc_protocol:
        if args.fedsc_landscape_points not in (0, *range(3, 52, 2)):
            parser.error('Use a landscape grid of 0 or an odd size from 3 to 51.')
        if args.fedsc_neighbors < 0:
            parser.error('--fedsc-neighbors must be nonnegative.')
        if not math.isfinite(args.fedsc_temperature) or args.fedsc_temperature <= 0:
            parser.error('--fedsc-temperature must be positive and finite.')
        if not math.isfinite(args.fedsc_cpdr_weight) or args.fedsc_cpdr_weight < 0:
            parser.error('--fedsc-cpdr-weight must be nonnegative and finite.')
        if not 0 <= args.fedsc_momentum < 1:
            parser.error('--fedsc-momentum must be in [0, 1).')
        if not math.isfinite(args.fedsc_weight_decay) or args.fedsc_weight_decay < 0:
            parser.error('--fedsc-weight-decay must be finite and nonnegative.')
        if not any(a.split('=')[0] in ('-lr', '--local_learning_rate') for a in sys.argv[1:]):
            args.local_learning_rate = 0.01

    if args.hera_communication == 'prototypes' and args.algorithm != 'HERAFL':
        parser.error('--hera-communication prototypes requires HERAFL.')
    if args.hera_local_only and args.hera_communication != 'prototypes':
        parser.error('--hera-local-only requires prototype communication.')
    if args.hera_resume and args.hera_communication != 'prototypes':
        parser.error('--hera-resume requires prototype communication.')
    if args.hera_semantic and args.algorithm != 'HERAFL':
        parser.error('--hera-semantic requires HERAFL.')
    if args.hera_global_align_weight and (args.algorithm != 'HERAFL' or args.hera_communication != 'parameters' or not args.hera_semantic):
        parser.error('--hera-global-align-weight requires HERAFL, parameter communication and --hera-semantic.')
    if args.reward_validation_fraction and not (args.aligned_comparison or args.algorithm in ('FedLoad', 'HERAFL')):
        parser.error('--reward-validation-fraction requires the aligned comparison protocol.')

    if args.aligned_comparison and args.algorithm not in ('FedAvg', 'FedLoad', 'HERAFL'):
        parser.error('--aligned-comparison supports FedAvg, FedLoad and HERAFL.')

    if args.aligned_comparison or args.algorithm in ('FedLoad', 'HERAFL'):
        config = Path('../dataset') / args.dataset / 'config.json'
        metadata = json.loads(config.read_text()) if config.exists() else {}
        defaults = {'model': ('CNN', ['-m', '--model']),
                    'global_rounds': (100, ['-gr', '--global_rounds']),
                    'num_clients': (metadata.get('num_clients', 20), ['-nc', '--num_clients']),
                    'num_classes': (metadata.get('num_classes', 10), ['-ncl', '--num_classes']),
                    'scenario': ('non-iid' if metadata.get('non_iid', False) else 'iid', ['--scenario']),
                    'join_ratio': (0.1, ['-jr', '--join_ratio']),
                    'batch_size': (64, ['-lbs', '--batch_size']),
                    'local_epochs': (10, ['-ls', '--local_epochs'])}
        for name, (value, flags) in defaults.items():
            if not any(a.split('=')[0] in flags for a in sys.argv[1:]):
                setattr(args, name, value)
        args.reference_training = args.model == 'MininetCNN'
        if args.reference_training and not any(a.split('=')[0] in ('-lr', '--local_learning_rate') for a in sys.argv[1:]):
            config = Path('../dataset') / args.dataset / 'config.json'
            dataset_name = json.loads(config.read_text()).get('dataset', args.dataset) if config.exists() else args.dataset
            args.local_learning_rate = 0.001 if dataset_name.lower().replace('-', '') in ('cifar10', 'cinic10') else 0.01

    if args.algorithm != 'FedSC' and args.model in ('VGG11', 'VGG16') and not any(a.split('=')[0] in ('-lr', '--local_learning_rate') for a in sys.argv[1:]):
        # The full-width VGG collapses with Adam at 1e-3 in the shared protocol.
        # Use the same stable default for all three algorithms.
        args.local_learning_rate = 0.0001

    os.environ["CUDA_VISIBLE_DEVICES"] = args.device_id

    if args.device == "cuda" and not torch.cuda.is_available():
        print("\ncuda is not avaiable.\n")
        args.device = "cpu"

    print("=" * 50)
    for arg in vars(args):
        print(arg, '=',getattr(args, arg))
    print("=" * 50)

    # with torch.profiler.profile(
    #     activities=[
    #         torch.profiler.ProfilerActivity.CPU,
    #         torch.profiler.ProfilerActivity.CUDA],
    #     profile_memory=True, 
    #     on_trace_ready=torch.profiler.tensorboard_trace_handler('./log')
    #     ) as prof:
    # with torch.autograd.profiler.profile(profile_memory=True) as prof:
    run(args)

    
    # print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=20))
    # print(f"\nTotal time cost: {round(time.time()-total_start, 2)}s.")
