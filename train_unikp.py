import torch
from build_vocab import WordVocab
from pretrain_trfm import TrfmSeq2seq
from utils import split
import json
from transformers import T5EncoderModel, T5Tokenizer
import re
import gc
from sklearn import metrics
from sklearn.ensemble import ExtraTreesRegressor
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from rdkit import Chem
import random
import pickle
from Bio import SeqIO
import math


def smiles_to_vec(Smiles):
    pad_index = 0
    unk_index = 1
    eos_index = 2
    sos_index = 3
    mask_index = 4
    vocab = WordVocab.load_vocab('vocab.pkl')
    def get_inputs(sm):
        seq_len = 220
        sm = sm.split()
        if len(sm)>218:
            # print('SMILES is too long ({:d})'.format(len(sm)))
            sm = sm[:109]+sm[-109:]
        ids = [vocab.stoi.get(token, unk_index) for token in sm]
        ids = [sos_index] + ids + [eos_index]
        seg = [1]*len(ids)
        padding = [pad_index]*(seq_len - len(ids))
        ids.extend(padding), seg.extend(padding)
        return ids, seg
    def get_array(smiles):
        x_id, x_seg = [], []
        for sm in smiles:
            a,b = get_inputs(sm)
            x_id.append(a)
            x_seg.append(b)
        return torch.tensor(x_id), torch.tensor(x_seg)
    trfm = TrfmSeq2seq(len(vocab), 256, len(vocab), 4)
    trfm.load_state_dict(torch.load('trfm_12_23000.pkl'))
    trfm.eval()
    x_split = [split(sm) for sm in Smiles]
    xid, xseg = get_array(x_split)
    X = trfm.encode(torch.t(xid))
    return X


def Seq_to_vec(Sequence):
    for i in range(len(Sequence)):
        if len(Sequence[i]) > 1000:
            Sequence[i] = Sequence[i][:500] + Sequence[i][-500:]
    sequences_Example = []
    for i in range(len(Sequence)):
        zj = ''
        for j in range(len(Sequence[i]) - 1):
            zj += Sequence[i][j] + ' '
        zj += Sequence[i][-1]
        sequences_Example.append(zj)
    tokenizer = T5Tokenizer.from_pretrained("prot_t5_xl_uniref50", do_lower_case=False)
    model = T5EncoderModel.from_pretrained("prot_t5_xl_uniref50")
    gc.collect()
    print(torch.cuda.is_available())
    # 'cuda:0' if torch.cuda.is_available() else
    device = torch.device('cuda:5' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    model = model.eval()
    features = []
    for i in range(len(sequences_Example)):
        print('For sequence ', str(i+1))
        sequences_Example_i = sequences_Example[i]
        sequences_Example_i = [re.sub(r"[UZOB]", "X", sequences_Example_i)]
        ids = tokenizer.batch_encode_plus(sequences_Example_i, add_special_tokens=True, padding=True)
        input_ids = torch.tensor(ids['input_ids']).to(device)
        attention_mask = torch.tensor(ids['attention_mask']).to(device)
        with torch.no_grad():
            embedding = model(input_ids=input_ids, attention_mask=attention_mask)
        embedding = embedding.last_hidden_state.cpu().numpy()
        for seq_num in range(len(embedding)):
            seq_len = (attention_mask[seq_num] == 1).sum()
            seq_emd = embedding[seq_num][:seq_len - 1]
            features.append(seq_emd)
    features_normalize = np.zeros([len(features), len(features[0][0])], dtype=float)
    for i in range(len(features)):
        for k in range(len(features[0][0])):
            for j in range(len(features[i])):
                features_normalize[i][k] += features[i][j][k]
            features_normalize[i][k] /= len(features[i])
    return features_normalize


def Kcat_predict(train_feature, test_feature, train_Label, test_Label):
        model = ExtraTreesRegressor(n_jobs=40)
        model.fit(train_feature, train_Label)
        Pre_all_label = model.predict(test_feature)
        test_r2 = r2_score(test_Label, Pre_all_label)
        pcc, p = pearsonr(test_Label, Pre_all_label)
        rmse = np.sqrt(mean_squared_error(test_Label, Pre_all_label))
        print(test_r2)
        print('pcc', pcc)
        print(rmse)
        # res.to_excel('PreKcat_new/'+str(i+1)+'_all_samples_metrics.xlsx')
        return Pre_all_label

def build_sequence_index_map(fasta_file):
    sequence_map = {str(record.seq): idx for idx, record in enumerate(SeqIO.parse(fasta_file, "fasta"))}
    return sequence_map

def read_dataset(df, fasta_file='/home/xiongwen/new_dlkcat/Data/kcat_prottrans/sequences_prottrans.fasta', train_test = 'Train'):
    # df = df[df['EnzymeType'].str.contains('wild')]
    # df = df[df['Have_id'] == 1]
    # if train_test == 'Test':
    #     df = df[(df['Value'] != 0) & (df['Have_id'] == 1)]
    # else:
    #     df = df[(df['Value'] != 0) & (df['Have_id'] == 1)]
    data_list = []
    sequence_map = build_sequence_index_map(fasta_file)
    for index, row in df.iterrows():
        value_list = []
        pocket_list = []
        pro_id = sequence_map.get(row['Sequence'], -1)
        if pro_id == -1:
            print('出现-1')
        row['Value'] = math.log2(row['Value'])
        task_type = 1

        value_list.append(row['Value'])
        value_list.append(-100)
        # if 'wild' in row['EnzymeType']:
        #     wild_value = torch.tensor([1])
        # else:
        #     wild_value = torch.tensor([0])’
        wild_value = torch.tensor([0])
        data_list.append([pro_id, pro_id, row['Smiles'], value_list, 0, task_type, row['EnzymeType'], pocket_list, row['Sequence'], wild_value,
                          row['UniprotID']])
    random.seed(40)  # 设置随机种子以保证结果可重复
    random.shuffle(data_list)
    train_list = data_list
    return train_list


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


if __name__ == '__main__':
    # Dataset Load
    # train_list_kcat = read_dataset(
    #     '/home/xiongwen/new_dlkcat/base_graphec/classification_feature/Train_kcat_prottrans_log2.csv',
    #     fasta_file='/home/xiongwen/new_dlkcat/Data/kcat_prottrans_classification/sequences_prottrans.fasta')
    # test_list_kcat = read_dataset(
    #     '/home/xiongwen/new_dlkcat/base_graphec/classification_feature/Test_kcat_prottrans_log2.csv',
    #     fasta_file='/home/xiongwen/new_dlkcat/Data/kcat_prottrans_classification/sequences_prottrans.fasta')

    train_df = pd.read_csv(
        '/home/xiongwen/DeepESI/data/kcat/Train_kcat_8_2_substrate.csv')
    test_df = pd.read_csv(
        '/home/xiongwen/DeepESI/data/kcat/Test_kcat_8_2_substrate.csv')
    # msa_dict = torch.load('/home/xiongwen/DeepESI/data/kcat_data_embedding/MSA_feature_dict_new.pt')
    # uniprot_keys = msa_dict.keys()
    # train_df = train_df[train_df['UniprotID'].isin(uniprot_keys)]
    # test_df = test_df[test_df['UniprotID'].isin(uniprot_keys)]
    train_list_kcat = read_dataset(train_df,
        fasta_file='/home/xiongwen/DeepESI/data/kcat_all_data_embedding/sequences_prottrans.fasta')
    test_list_kcat = read_dataset(test_df,
        fasta_file='/home/xiongwen/DeepESI/data/kcat_all_data_embedding/sequences_prottrans.fasta')

    # train_list_kcat = read_dataset(
    #     '/home/xiongwen/DeepESI/data/kcat_uniprot_id/train_kcat_rank.csv',
    #     fasta_file='/home/xiongwen/DLKcat2/data/kcat_data_embedding/sequences_prottrans.fasta')
    # test_list_kcat = read_dataset(
    #     '/home/xiongwen/DeepESI/data/kcat_uniprot_id/test_kcat_rank.csv',
    #     fasta_file='/home/xiongwen/DLKcat2/data/kcat_data_embedding/sequences_prottrans.fasta')
    # test_df = pd.read_csv('/home/xiongwen/DeepESI/data/kcat_uniprot_id/test_kcat_rank.csv')
    # for index, row in test_df.iterrows():
    #     test_df.at[index, 'Smiles'] = normalize_smiles(row['Smiles'])
    # print(len(datasets))
    train_sequence_id = [x[1] for x in train_list_kcat]
    train_Smiles = [normalize_smiles(x[2]) for x in train_list_kcat]
    train_Label = [x[3][0] for x in train_list_kcat]
    train_seq = [x[8] for x in train_list_kcat]
    train_type = [x[9] for x in train_list_kcat]
    train_uniprot = [x[10] for x in train_list_kcat]

    test_sequence_id = [x[1] for x in test_list_kcat]
    test_Smiles = [normalize_smiles(x[2]) for x in test_list_kcat]
    test_Label = [x[3][0] for x in test_list_kcat]
    test_seq = [x[8]for x in test_list_kcat]
    test_type = [x[9] for x in test_list_kcat]
    test_uniprot = [x[10] for x in test_list_kcat]

    train_smiles_input = smiles_to_vec(train_Smiles)
    test_smiles_input = smiles_to_vec(test_Smiles)
    print(train_smiles_input.shape)


    prottrans_dict = torch.load('/home/xiongwen/DeepESI/data/kcat_all_data_embedding/prottrans_feature_dict.pt')
    # clean_dict = torch.load('/home/xiongwen/DeepESI/clean_embedding_dict.pt')


    # train_seq_input = np.array(
    #     [torch.mean(prottrans_dict[x][0][:len(prottrans_dict[x][0])], dim=0, keepdim=True).squeeze(0).tolist() for x
    #      in train_sequence_id])
    # test_seq_input = np.array(
    #     [torch.mean(prottrans_dict[x][0][:len(prottrans_dict[x][0])], dim=0, keepdim=True).squeeze(0).tolist() for x
    #      in test_sequence_id])

    train_seq_input = np.array([
        torch.mean(prottrans_dict[x][1][prottrans_dict[x][2].bool()], dim=0).tolist()
        for x in train_sequence_id
    ])

    # train_clean_input = np.array([
    #     clean_dict[x].tolist()
    #     for x in train_sequence_id
    # ])

    # train_msa_input = np.array([
    #     torch.mean(msa_dict[x][1][msa_dict[x][2].bool()], dim=0).tolist()
    #     for x in train_uniprot
    # ])

    test_seq_input = np.array([
        torch.mean(prottrans_dict[x][1][prottrans_dict[x][2].bool()], dim=0).tolist()
        for x in test_sequence_id
    ])
    # test_clean_input = np.array([
    #     clean_dict[x].tolist()
    #     for x in test_sequence_id
    # ])

    # test_msa_input = np.array([
    #     torch.mean(msa_dict[x][1][msa_dict[x][2].bool()], dim=0).tolist()
    #     for x in test_uniprot
    # ])
    print(train_seq_input.shape)
    # print(train_clean_input.shape)
    train_type_input = np.array(train_type)
    test_type_input = np.array(test_type)
    # Feature Extractor

    # train_feature = np.concatenate((train_smiles_input, train_msa_input), axis=1)
    # test_feature = np.concatenate((test_smiles_input, test_msa_input), axis=1)
    train_feature = np.concatenate((train_smiles_input, train_seq_input), axis=1)
    test_feature = np.concatenate((test_smiles_input, test_seq_input), axis=1)

    # train_feature = np.concatenate((train_seq_input), axis=1)
    # test_feature = np.concatenate((test_seq_input), axis=1)
    # with open("PreKcat_new/features_16838_PreKcat.pkl", "wb") as f:
    #     pickle.dump(feature, f)
    train_Label = np.array(train_Label)
    test_Label = np.array(test_Label)
    # Modelling
    kcat_pred = Kcat_predict(train_feature, test_feature, train_Label, test_Label)
    for i in range(len(test_Label)):
        seq = test_list_kcat[i][8]
        smiles = test_list_kcat[i][2]
        test_df.loc[(test_df['Sequence'] == seq) & (test_df['Smiles'] == smiles), 'predict kcat'] = kcat_pred[i]
        test_df.loc[(test_df['Sequence'] == seq) & (test_df['Smiles'] == smiles), 'kcat'] = test_Label[i]
    test_df.to_csv('/home/xiongwen/DeepESI/data/kcat/Test_kcat_UniKP_substrate_result.csv', index=False)