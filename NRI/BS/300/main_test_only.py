import time
import argparse
import pickle
import os
import datetime
import torch
import torch.optim as optim
from torch.optim import lr_scheduler
import numpy as np
import torch.nn.functional as F

from utils import *
from modules import *

parser = argparse.ArgumentParser(
    'Neural relational inference for molecular dynamics simulations')
parser.add_argument('--num-residues', type=int, default=444,
                    help='Number of residues of the PDB.')
parser.add_argument('--save-folder', type=str, default='logs',
                    help='Where to save the trained model, leave empty to not save anything.')
parser.add_argument('--load-folder', type=str, default='',
                    help='Where to load the trained model if finetunning. ' +
                         'Leave empty to train from scratch')
parser.add_argument('--edge-types', type=int, default=4,
                    help='The number of edge types to infer.')
parser.add_argument('--dims', type=int, default=6,
                    help='The number of input dimensions used in study( position (X,Y,Z) + velocity (X,Y,Z) ). ')
parser.add_argument('--timesteps', type=int, default=50,
                    help='The number of time steps per sample. Actually is 50')
parser.add_argument('--prediction-steps', type=int, default=1, metavar='N',
                    help='Num steps to predict before re-using teacher forcing.')
parser.add_argument('--no-cuda', action='store_true', default=False,
                    help='Disables CUDA training.')
parser.add_argument('--seed', type=int, default=42, help='Random seed.')
parser.add_argument('--epochs', type=int, default=500,
                    help='Number of epochs to train.')
parser.add_argument('--batch-size', type=int, default=1,
                    help='Number of samples per batch.')
parser.add_argument('--lr', type=float, default=0.0005,
                    help='Initial learning rate.')
parser.add_argument('--encoder-hidden', type=int, default=256,
                    help='Number of hidden units in encoder.')
parser.add_argument('--decoder-hidden', type=int, default=256,
                    help='Number of hidden units in decoder.')
parser.add_argument('--temp', type=float, default=0.5,
                    help='Temperature for Gumbel softmax.')
parser.add_argument('--encoder', type=str, default='mlp',
                    help='Type of path encoder model (mlp or cnn).')
parser.add_argument('--decoder', type=str, default='rnn',
                    help='Type of decoder model (mlp, rnn, or sim).')
parser.add_argument('--no-factor', action='store_true', default=False,
                    help='Disables factor graph model.')
parser.add_argument('--encoder-dropout', type=float, default=0.0,
                    help='Dropout rate (1 - keep probability) in encoder.')
parser.add_argument('--decoder-dropout', type=float, default=0.0,
                    help='Dropout rate (1 - keep probability) in decoder.')
parser.add_argument('--lr-decay', type=int, default=200,
                    help='After how epochs to decay LR by a factor of gamma.')
parser.add_argument('--gamma', type=float, default=0.5,
                    help='LR decay factor.')
parser.add_argument('--skip-first', action='store_true', default=True,
                    help='Skip first edge type in decoder, i.e. it represents no-edge.')
parser.add_argument('--var', type=float, default=5e-5,
                    help='Output variance.')
parser.add_argument('--hard', action='store_true', default=True,
                    help='Uses discrete samples in training forward pass.')
parser.add_argument('--prior', action='store_true', default=True,
                    help='Whether to use sparsity prior.')
parser.add_argument('--dynamic-graph', action='store_true', default=True,
                    help='Whether test with dynamically re-computed graph.')
parser.add_argument('--number-expstart', type=int, default=0,
                    help='start number of experiments.')
parser.add_argument('--number-exp', type=int, default=96,
                    help='number of experiments.')

args = parser.parse_args()
args.cuda = not args.no_cuda and torch.cuda.is_available()
args.factor = not args.no_factor

if args.cuda:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

print(args)

# ==========================================
# 🌟 核心修改 1: 双卡设备分配
# ==========================================
if args.cuda and torch.cuda.device_count() >= 2:
    print("Detected multiple GPUs. Using Model Parallelism (Encoder on GPU 0, Decoder on GPU 1).")
    device_enc = torch.device('cuda:0')
    device_dec = torch.device('cuda:1')
else:
    print("Warning: Only one GPU detected or CUDA disabled. Running entirely on single device.")
    device_enc = torch.device('cuda' if args.cuda else 'cpu')
    device_dec = device_enc

np.random.seed(args.seed)
torch.manual_seed(args.seed)
if args.cuda:
    torch.cuda.manual_seed(args.seed)

if args.dynamic_graph:
    print("Testing with dynamically re-computed graph.")

log = None
if args.save_folder:
    now = datetime.datetime.now()
    timestamp = now.isoformat()
    save_folder = args.save_folder+'/'
    if not os.path.isdir(save_folder):
        os.makedirs(save_folder, exist_ok=True)
    meta_file = os.path.join(save_folder, 'metadata.pkl')
    encoder_file = os.path.join(save_folder, 'encoder.pt')
    decoder_file = os.path.join(save_folder, 'decoder.pt')

    log_file = os.path.join(save_folder, 'log.txt')
    log = open(log_file, 'w')

    pickle.dump({'args': args}, open(meta_file, "wb"))

train_loader, valid_loader, test_loader, loc_max, loc_min, vel_max, vel_min = load_dataset_train_valid_test(
    args.batch_size, args.number_exp, args.number_expstart, args.dims)

# ==========================================
# 🌟 核心修改 2: 生成分别存放在两张卡上的消息传递矩阵
# ==========================================
off_diag = np.ones([args.num_residues, args.num_residues]) - np.eye(args.num_residues)
rel_rec_numpy = np.array(encode_onehot(np.where(off_diag)[1]), dtype=np.float32)
rel_send_numpy = np.array(encode_onehot(np.where(off_diag)[0]), dtype=np.float32)

# GPU 0 专属矩阵 (给 Encoder)
rel_rec_enc = torch.FloatTensor(rel_rec_numpy).to(device_enc)
rel_send_enc = torch.FloatTensor(rel_send_numpy).to(device_enc)

# GPU 1 专属矩阵 (给 Decoder)
rel_rec_dec = torch.FloatTensor(rel_rec_numpy).to(device_dec)
rel_send_dec = torch.FloatTensor(rel_send_numpy).to(device_dec)

if args.encoder == 'mlp':
    encoder = MLPEncoder(args.timesteps * args.dims, args.encoder_hidden, args.edge_types, args.encoder_dropout, args.factor)
elif args.encoder == 'cnn':
    encoder = CNNEncoder(args.dims, args.encoder_hidden, args.edge_types, args.encoder_dropout, args.factor)

if args.decoder == 'mlp':
    decoder = MLPDecoder(n_in_node=args.dims, edge_types=args.edge_types, msg_hid=args.decoder_hidden, msg_out=args.decoder_hidden, n_hid=args.decoder_hidden, do_prob=args.decoder_dropout, skip_first=args.skip_first)
elif args.decoder == 'rnn':
    decoder = RNNDecoder(n_in_node=args.dims, edge_types=args.edge_types, n_hid=args.decoder_hidden, do_prob=args.decoder_dropout, skip_first=args.skip_first)
elif args.decoder == 'sim':
    decoder = SimulationDecoder(loc_max, loc_min, vel_max, vel_min, args.suffix)

if args.load_folder:
    encoder_file = os.path.join(args.load_folder, 'encoder.pt')
    encoder.load_state_dict(torch.load(encoder_file, map_location=device_enc))
    decoder_file = os.path.join(args.load_folder, 'decoder.pt')
    decoder.load_state_dict(torch.load(decoder_file, map_location=device_dec))
    args.save_folder = False

# ==========================================
# 🌟 核心修改 3: 分配模型到不同显卡并联合优化
# ==========================================
encoder = encoder.to(device_enc)
decoder = decoder.to(device_dec)

# if args.cuda and int(torch.__version__.split('.')[0]) >= 2:
#     print("Compiling models for faster execution...")
#     encoder = torch.compile(encoder)
#     decoder = torch.compile(decoder)

optimizer = optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=args.lr)
scheduler = lr_scheduler.StepLR(optimizer, step_size=args.lr_decay, gamma=args.gamma)

# 注意：双卡环境下 AMP Scaler 依然全局可用
scaler = torch.amp.GradScaler('cuda') if args.cuda else None

if args.prior:
    prior = np.array([0.91, 0.03, 0.03, 0.03]) 
    # Prior 计算放在 GPU 0 (跟 KL loss 一起算)
    log_prior_enc = torch.FloatTensor(np.log(prior)).unsqueeze(0).unsqueeze(0).to(device_enc)

def train(epoch, best_val_loss):
    t = time.time()
    nll_train = []
    acc_train = []
    kl_train = []
    mse_train = []
    edges_train = []
    probs_train = []

    encoder.train()
    decoder.train()

    for batch_idx, (data, relations) in enumerate(train_loader):
        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(device_type='cuda' if args.cuda else 'cpu', dtype=torch.bfloat16):
            # ==========================================
            # 🌟 核心修改 4: 训练循环中的跨卡数据接力
            # ==========================================
            
            # --- 阶段 1: 在 GPU 0 上运行 Encoder ---
            data_enc = data.to(device_enc, non_blocking=True)
            relations_enc = relations.to(device_enc, non_blocking=True)
            
            logits = encoder(data_enc, rel_rec_enc, rel_send_enc)
            edges = gumbel_softmax(logits, tau=args.temp, hard=args.hard)
            prob = my_softmax(logits, -1)

            if args.prior:
                loss_kl = kl_categorical(prob, log_prior_enc, args.num_residues)
            else:
                loss_kl = kl_categorical_uniform(prob, args.num_residues, args.edge_types)

            # --- 阶段 2: 数据跨过 PCIe 总线，转移到 GPU 1 ---
            edges_dec = edges.to(device_dec)
            data_dec = data.to(device_dec, non_blocking=True)
            
            # --- 阶段 3: 在 GPU 1 上运行 Decoder ---
            if args.decoder == 'rnn':
                output = decoder(data_dec, edges_dec, rel_rec_dec, rel_send_dec, 50,
                                 burn_in=True,
                                 burn_in_steps=args.timesteps - args.prediction_steps)
            else:
                output = decoder(data_dec, edges_dec, rel_rec_dec, rel_send_dec, args.prediction_steps)

            target_dec = data_dec[:, :, 1:, :]
            loss_nll = nll_gaussian(output, target_dec, args.var)

            # --- 阶段 4: 在 GPU 1 上汇总损失 ---
            loss = loss_nll + loss_kl.to(device_dec)

        # 准确率在 GPU 0 上算
        acc = edge_accuracy(logits, relations_enc)
        acc_train.append(acc)

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        mse_train.append(F.mse_loss(output.float(), target_dec.float()).item())
        nll_train.append(loss_nll.item())
        kl_train.append(loss_kl.item())
        _, edges_t = edges.max(-1)
        edges_train.append(edges_t.detach().cpu().numpy())
        probs_train.append(prob.detach().cpu().numpy())

    scheduler.step()
    nll_val = []
    acc_val = []
    kl_val = []
    mse_val = []

    encoder.eval()
    decoder.eval()
    
    # Validation 也要接力
    for batch_idx, (data, relations) in enumerate(valid_loader):
        with torch.no_grad():
            with torch.autocast(device_type='cuda' if args.cuda else 'cpu', dtype=torch.bfloat16):
                data_enc = data.to(device_enc, non_blocking=True)
                relations_enc = relations.to(device_enc, non_blocking=True)
                
                logits = encoder(data_enc, rel_rec_enc, rel_send_enc)
                edges = gumbel_softmax(logits, tau=args.temp, hard=True)
                prob = my_softmax(logits, -1)
                
                loss_kl = kl_categorical_uniform(prob, args.num_residues, args.edge_types)

                edges_dec = edges.to(device_dec)
                data_dec = data.to(device_dec, non_blocking=True)

                output = decoder(data_dec, edges_dec, rel_rec_dec, rel_send_dec, 1)

                target_dec = data_dec[:, :, 1:, :]
                loss_nll = nll_gaussian(output, target_dec, args.var)

        acc = edge_accuracy(logits, relations_enc)
        acc_val.append(acc)
        mse_val.append(F.mse_loss(output.float(), target_dec.float()).item())
        nll_val.append(loss_nll.item())
        kl_val.append(loss_kl.item())

    print('Epoch: {:04d}'.format(epoch),
          'nll_train: {:.10f}'.format(np.mean(np.array(nll_train))),
          'kl_train: {:.10f}'.format(np.mean(np.array(kl_train))),
          'mse_train: {:.10f}'.format(np.mean(np.array(mse_train))),
          'acc_train: {:.10f}'.format(np.mean(np.array(acc_train))),
          'nll_val: {:.10f}'.format(np.mean(np.array(nll_val))),
          'kl_val: {:.10f}'.format(np.mean(np.array(kl_val))),
          'mse_val: {:.10f}'.format(np.mean(np.array(mse_val))),
          'acc_val: {:.10f}'.format(np.mean(np.array(acc_val))),
          'time: {:.4f}s'.format(time.time() - t))
          
    edges_train = np.concatenate(edges_train)
    probs_train = np.concatenate(probs_train)
    
    if args.save_folder and np.mean(np.array(nll_val)) < best_val_loss:
        torch.save(encoder._orig_mod.state_dict() if hasattr(encoder, '_orig_mod') else encoder.state_dict(), encoder_file)
        torch.save(decoder._orig_mod.state_dict() if hasattr(decoder, '_orig_mod') else decoder.state_dict(), decoder_file)
        print('Best model so far, saving...')

    return encoder, decoder, edges_train, probs_train, np.mean(np.array(nll_val))

def test():
    acc_test = []
    nll_test = []
    kl_test = []
    mse_test = []
    edges_test = []
    probs_test = []
    tot_mse = 0
    counter = 0

    encoder.eval()
    decoder.eval()
    
    enc_target = encoder._orig_mod if hasattr(encoder, '_orig_mod') else encoder
    dec_target = decoder._orig_mod if hasattr(decoder, '_orig_mod') else decoder
    enc_target.load_state_dict(torch.load(encoder_file, map_location=device_enc))
    dec_target.load_state_dict(torch.load(decoder_file, map_location=device_dec))

    for batch_idx, (data, relations) in enumerate(test_loader):
        with torch.no_grad():
            with torch.autocast(device_type='cuda' if args.cuda else 'cpu', dtype=torch.bfloat16):
                assert (data.size(2)) >= args.timesteps

                data_enc = data.to(device_enc, non_blocking=True)
                relations_enc = relations.to(device_enc, non_blocking=True)

                data_encoder = data_enc[:, :, :args.timesteps, :].contiguous()
                data_decoder_enc = data_enc[:, :, -args.timesteps:, :].contiguous()

                logits = encoder(data_encoder, rel_rec_enc, rel_send_enc)
                edges = gumbel_softmax(logits, tau=args.temp, hard=True)
                prob = my_softmax(logits, -1)
                
                loss_kl = kl_categorical_uniform(prob, args.num_residues, args.edge_types)

                # Transfer to Decoder (GPU 1)
                edges_dec = edges.to(device_dec)
                data_dec = data.to(device_dec, non_blocking=True)
                data_decoder_dec = data_dec[:, :, -args.timesteps:, :].contiguous()

                output = decoder(data_decoder_dec, edges_dec, rel_rec_dec, rel_send_dec, 1)

                target_dec = data_decoder_dec[:, :, 1:, :]
                loss_nll = nll_gaussian(output, target_dec, args.var)

            acc = edge_accuracy(logits, relations_enc)
            acc_test.append(acc)

            mse_test.append(F.mse_loss(output.float(), target_dec.float()).item())
            nll_test.append(loss_nll.item())
            kl_test.append(loss_kl.item())
            _, edges_t = edges.max(-1)
            edges_test.append(edges_t.detach().cpu().numpy())
            probs_test.append(prob.detach().cpu().numpy())

            with torch.autocast(device_type='cuda' if args.cuda else 'cpu', dtype=torch.bfloat16):
                if args.decoder == 'rnn':
                    if args.dynamic_graph:
                        # 注意：dynamic_graph 测试极其耗费显存。
                        # 这里需要在 Decoder 内部调用 Encoder，会导致跨卡回传，逻辑复杂。
                        # 强烈建议在超大体系测试时关闭 --dynamic-graph
                        print("WARNING: dynamic_graph test with Model Parallelism may be slow.")
                        output = decoder(data_dec, edges_dec, rel_rec_dec, rel_send_dec, 50,
                                         burn_in=False, burn_in_steps=args.timesteps,
                                         dynamic_graph=True, encoder=encoder,
                                         temp=args.temp, device_enc=device_enc) # 传入 device_enc 供内部回传
                    else:
                        output = decoder(data_dec, edges_dec, rel_rec_dec, rel_send_dec, 50,
                                         burn_in=True, burn_in_steps=args.timesteps)
                    target_dec = data_dec[:, :, 1:, :]
                else:
                    data_plot = data_dec[:, :, 0:0 + 21, :].contiguous()
                    output = decoder(data_plot, edges_dec, rel_rec_dec, rel_send_dec, 20)
                    target_dec = data_plot[:, :, 1:, :]

            mse = ((target_dec.float() - output.float()) ** 2).mean(dim=0).mean(dim=0).mean(dim=-1)
            tot_mse += mse.detach().cpu().numpy()
            counter += 1

    mean_mse = tot_mse / counter
    mse_str = '['
    for mse_step in mean_mse[:-1]:
        mse_str += " {:.12f} ,".format(mse_step)
    mse_str += " {:.12f} ".format(mean_mse[-1])
    mse_str += ']'

    print('--------------------------------')
    print('--------Testing-----------------')
    print('--------------------------------')
    print('nll_test: {:.10f}'.format(np.mean(nll_test)),
          'kl_test: {:.10f}'.format(np.mean(kl_test)),
          'mse_test: {:.10f}'.format(np.mean(mse_test)),
          'acc_test: {:.10f}'.format(np.mean(acc_test)))
    print('MSE: {}'.format(mse_str))
    
    edges_test = np.concatenate(edges_test)
    probs_test = np.concatenate(probs_test)
    return edges_test, probs_test

# ==========================================================
# Test Only Mode (epochs == 0)
# ==========================================================
if args.epochs == 0:

    print("--------------------------------")
    print("Running TEST ONLY ...")
    print("--------------------------------")

    edges_test, probs_test = test()

    if args.save_folder:
        np.save(os.path.join(args.save_folder, "out_edges_test.npy"), edges_test)
        np.save(os.path.join(args.save_folder, "out_probs_test.npy"), probs_test)

        print("Saved:")
        print("  out_edges_test.npy")
        print("  out_probs_test.npy")

else:

    print("Start Training...")
    t_total = time.time()
    best_val_loss = np.inf
    best_epoch = 0

    for epoch in range(args.epochs):
        encoder, decoder, edges_train, probs_train, val_loss = train(epoch, best_val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch

    if args.save_folder:
        np.save(os.path.join(args.save_folder, "out_edges_train.npy"), edges_train)
        np.save(os.path.join(args.save_folder, "out_probs_train.npy"), probs_train)

    print("Optimization Finished!")
    print("Best Epoch: {:04d}".format(best_epoch))

    edges_test, probs_test = test()

    if args.save_folder:
        np.save(os.path.join(args.save_folder, "out_edges_test.npy"), edges_test)
        np.save(os.path.join(args.save_folder, "out_probs_test.npy"), probs_test)

        print("Saved:")
        print("  out_edges_test.npy")
        print("  out_probs_test.npy")

if log is not None:
    log.close()
