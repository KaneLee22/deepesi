import torch
from transformers import T5EncoderModel, T5Tokenizer
import re
import gc
import numpy as np
import pandas as pd
from rdkit import Chem
from os.path import join
import pickle
from tqdm import tqdm
from rdkit.Chem import MACCSkeys


def normalize_smiles(smiles):
    """
    规范化 SMILES 字符串并添加氢原子.

    :param smiles_list: SMILES 字符串的列表
    :return: 规范化后的 SMILES 字符串列表
    """
    normalized = ''
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is not None:
            # mol = Chem.AddHs(mol)
            normalized = Chem.MolToSmiles(mol, canonical=True)
        else:
            print(f"Invalid SMILES: {smiles}")
    except Exception as e:
        print(f"Error processing SMILES {smiles}: {e}")

    return normalized


def pad_and_mask(emb, max_len):
    if len(emb) < max_len:
        padded_emb = np.pad(emb, ((0, max_len - len(emb)), (0, 0)), mode='constant', constant_values=0)
        mask = np.concatenate([np.ones(len(emb)), np.zeros(max_len - len(emb))])
    else:
        padded_emb = emb[:max_len]
        mask = np.ones(max_len)
    return torch.FloatTensor(padded_emb), torch.BoolTensor(mask)


def get_molT5_embed(smiles_list, outpath):
    Molt5_model = "/home/xiongwen/software/molt5-base-smiles2caption"
    tokenizer = T5Tokenizer.from_pretrained(Molt5_model)
    model = T5EncoderModel.from_pretrained(Molt5_model)
    N_smiles = len(smiles_list)
    smiles_reprs = {}
    if len(set(smiles_list)) == 1:
        input_ids = tokenizer(smiles_list[0], return_tensors="pt").input_ids
        outputs = model(input_ids=input_ids)
        last_hidden_states = outputs.last_hidden_state
        embed = torch.mean(last_hidden_states[0][:-1, :], axis=0).detach().cpu().numpy()
        final_values = np.concatenate([embed.reshape(1, -1)] * N_smiles, axis=0)
    else:
        final_values = []
        for smile in tqdm(smiles_list):
            input_ids = tokenizer(smile, return_tensors="pt").input_ids
            outputs = model(input_ids=input_ids)
            last_hidden_states = outputs.last_hidden_state
            embed = torch.mean(last_hidden_states[0][:-1, :], axis=0).detach().cpu().numpy()
            # seq_emb_pad, seq_mask = pad_and_mask(seq_emb, 1024)
            smiles_reprs[smile] = embed
            final_values.append(embed.reshape(1, -1))
    with open(join(outpath, "SMILES", "SMILES_embedding_molT5"+".pkl"), 'wb') as handle:
        pickle.dump(smiles_reprs, handle, protocol=pickle.HIGHEST_PROTOCOL)
        # final_values = np.concatenate(final_values, axis=0)
    # return smiles_reprs


def get_molT5_embed_all(smiles_list, outpath):
    Molt5_model = "/home/xiongwen/software/molt5-base-smiles2caption"
    tokenizer = T5Tokenizer.from_pretrained(Molt5_model)
    model = T5EncoderModel.from_pretrained(Molt5_model)
    N_smiles = len(smiles_list)
    smiles_reprs = {}
    if len(set(smiles_list)) == 1:
        input_ids = tokenizer(smiles_list[0], return_tensors="pt").input_ids
        outputs = model(input_ids=input_ids)
        last_hidden_states = outputs.last_hidden_state
        embed = torch.mean(last_hidden_states[0][:-1, :], axis=0).detach().cpu().numpy()
        final_values = np.concatenate([embed.reshape(1, -1)] * N_smiles, axis=0)
    else:
        for smile in tqdm(smiles_list):
            input_ids = tokenizer(smile, return_tensors="pt").input_ids
            outputs = model(input_ids=input_ids)
            last_hidden_states = outputs.last_hidden_state
            smiles_embed = last_hidden_states[0][:-1, :].detach().cpu().numpy()
            seq_emb_pad, seq_mask = pad_and_mask(smiles_embed, 512)
            smiles_reprs[smile] = [smiles_embed, seq_emb_pad, seq_mask]
    with open(join(outpath, "SMILES", "SMILES_embedding_molT5_all"+".pkl"), 'wb') as handle:
        pickle.dump(smiles_reprs, handle, protocol=pickle.HIGHEST_PROTOCOL)
        # final_values = np.concatenate(final_values, axis=0)

if __name__ == '__main__':
    df = pd.read_csv('/home/xiongwen/DeepESI/data/kcat_pair/Train_pair_sub_kcat.csv')
    df_test = pd.read_csv('/home/xiongwen/DeepESI/data/kcat_pair/Test_pair_sub_kcat.csv')
    df = pd.concat([df, df_test])
    smiles_list = list(set(df['Smiles_1'].tolist()))
    smiles_list_2 = list(set(df['Smiles_2'].tolist()))
    smiles_list.extend(smiles_list_2)
    smiles_list = sorted(list(set(smiles_list)))
    smiles_list = [normalize_smiles(x) for x in smiles_list if isinstance(x, str)]
    smiles_list = sorted(list(set(smiles_list)))
    get_molT5_embed(smiles_list, '/home/xiongwen/DeepESI/data/kcat_all_data_embedding/')
    # get_molT5_embed_all(smiles_list, '/home/xiongwen/DLKcat2/data/kcat_data_embedding/')