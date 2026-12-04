from scipy.stats import pearsonr 
from tqdm import tqdm
import pandas as pd
import numpy as np
import os
import sys
from typing import Dict, Tuple, List, Optional
from collections import defaultdict
from scipy.sparse import csr_matrix, save_npz, load_npz, csc_matrix, vstack
from scipy.spatial.distance import cdist
import json
from scipy.stats import norm
import glob
import multiprocessing 
from functools import partial
from statsmodels.robust import mad
import subprocess
from scipy import sparse
from pathlib import Path

from . import Processing



def run_cicero_connections(
    input_csv,
    genome,
    r_path,
    output_txt,
    overwrite=False,
):
    """
    Run Cicero and return the generated Cicero connection table.

    Parameters
    ----------
    input_csv : str or pathlib.Path
        Path to the ATAC matrix CSV file used as Cicero input.

    genome : str
        Genome version passed to Cicero, for example "mm10" or "hg38".

    r_path : str or pathlib.Path
        Directory containing `run_Cicero.R`.

    output_txt : str or pathlib.Path
        Path where the Cicero connection TXT file will be saved.

    overwrite : bool, default False
        Whether to rerun Cicero if `output_txt` already exists.

    Returns
    -------
    pandas.DataFrame
        Cicero peak-peak co-accessibility connection table.
    """

    input_csv = Path(input_csv).expanduser().resolve()
    r_path = Path(r_path).expanduser().resolve()
    output_txt = Path(output_txt).expanduser().resolve()

    r_script = r_path / "run_Cicero.R"

    if not input_csv.exists():
        raise FileNotFoundError(f"input_csv does not exist: {input_csv}")

    if not r_script.exists():
        raise FileNotFoundError(f"run_Cicero.R does not exist: {r_script}")

    output_txt.parent.mkdir(parents=True, exist_ok=True)

    if overwrite or not output_txt.exists():
        subprocess.run(
            [
                "Rscript",
                str(r_script),
                str(input_csv),
                genome,
                str(output_txt),
            ],
            check=True,
        )

    if not output_txt.exists():
        raise FileNotFoundError(f"Cicero output was not generated: {output_txt}")

    cicero_conn = pd.read_csv(output_txt, sep="\t")

    if "coaccess" in cicero_conn.columns:
        cicero_conn["coaccess"] = cicero_conn["coaccess"].abs()

    return cicero_conn


def get_peak_TG_connection(
    mc_adata,
    gene_info,
    scope=2000,
    cicero_cutoff=0.5,
    peak_peak_file=None,
    atac_path=None,
    genome=None,
    r_path=None,
    cicero_output_txt=None,
    overwrite_cicero=False
):
    """
    Build target gene - regulatory element connections using gene location
    and Cicero peak-peak coaccessibility.

    Parameters
    ----------
    mc_adata: anndata.AnnData
        Annotated data object containing the single-cell data.

    gene_info : pandas.DataFrame
        Gene TSS table. It should contain chr/start/end/Gene or
        chr/starts/ends/genes columns.

    scope : int, default 2000
        Search range around gene TSS for nearby peaks.

    cicero_cutoff : float, default 0.5
        Coaccessibility cutoff for Cicero peak-peak links.

    peak_peak_file : str or pathlib.Path, optional
        Existing Cicero/peak-peak result file. Expected columns:
        Peak1, Peak2, coaccess.
        If provided, the function reads this file directly and does not run Cicero.

    atac_path : str or pathlib.Path, optional
        ATAC count CSV path used to run Cicero if peak_peak_file is None.

    genome : str, optional
        Genome passed to Cicero, for example "mm10" or "hg38".

    r_path : str or pathlib.Path, optional
        Directory containing run_Cicero.R.

    cicero_output_txt : str or pathlib.Path, optional
        Output path for Cicero result if Cicero needs to be run.

    overwrite_cicero : bool, default False
        Whether to rerun Cicero if cicero_output_txt already exists.

    Returns
    -------
    andata.AnnData
    """

    gene_info = gene_info.copy()

    gene_info = gene_info.rename(
        columns={
            "start": "starts",
            "end": "ends",
            "Gene": "genes",
        }
    )

    marker_genes_df = mc_adata.uns.get("marker_genes", pd.DataFrame())
    marker_genes = list(set(marker_genes_df['gene'].tolist()))
    peaks_to_filter = mc_adata.uns.get("peak_lst", [])

    filtered_peaks, genes_peaks = Processing.select_peaks_by_genes_location(
        gene_info=gene_info,
        hvg_genes=marker_genes,
        peaks_to_filter=peaks_to_filter,
        scope=scope,
    )

    if peak_peak_file is not None:
        peak_peak_file = Path(peak_peak_file).expanduser().resolve()

        if not peak_peak_file.exists():
            raise FileNotFoundError(f"peak_peak_file does not exist: {peak_peak_file}")

        cicero_conn = pd.read_csv(peak_peak_file, sep="\t")

    else:
        if atac_path is None or genome is None or r_path is None or cicero_output_txt is None:
            raise ValueError(
                "If peak_peak_file is None, you must provide "
                "atac_path, genome, r_path, and cicero_output_txt to run Cicero."
            )

        cicero_conn = run_cicero_connections(
            input_csv=atac_path,
            genome=genome,
            r_path=r_path,
            output_txt=cicero_output_txt,
            overwrite=overwrite_cicero,
        )

    required_cols = {"Peak1", "Peak2", "coaccess"}
    missing_cols = required_cols.difference(cicero_conn.columns)

    if missing_cols:
        raise ValueError(
            f"peak-peak file must contain columns {required_cols}, "
            f"missing: {missing_cols}"
        )

    cicero_conn = cicero_conn.copy()
    cicero_conn["coaccess"] = cicero_conn["coaccess"].abs()

    genes_all_lst = []
    peaks_all_lst = []
    scores_all_lst = []

    for gene, peak_list in tqdm(genes_peaks.items(), desc="Processing genes"):
        peaks_lst, scores_lst = Processing.cicero_peaks_peaks_score(
            cicero_conn,
            peak_list,
            cicero_cutoff,
        )

        if peaks_lst:
            genes_all_lst.extend([gene] * len(peaks_lst))
            peaks_all_lst.extend(peaks_lst)
            scores_all_lst.extend(scores_lst)

    TG_RE_score_df = pd.DataFrame(
        {
            "genes": genes_all_lst,
            "peaks": peaks_all_lst,
            "scores": scores_all_lst,
        }
    )

    filtered_cicero = cicero_conn[cicero_conn["coaccess"] >= cicero_cutoff].copy()

    genes_peaks_cicero = {}

    for gene, peak_list in tqdm(genes_peaks.items(), desc="Processing genes"):
        gene_peak_dict = Processing.cicero_peaks_peaks(
            filtered_cicero,
            peak_list,
            cicero_cutoff,
        )

        if gene_peak_dict:
            combined_list = list({
                peak
                for peak_group in gene_peak_dict.values()
                for peak in peak_group
            })
            genes_peaks_cicero[gene] = combined_list

    mc_adata.uns["cicero_conn"] = cicero_conn
    mc_adata.uns["peak-TG_links"] = TG_RE_score_df

    return mc_adata



def calculate_tf_re(tf_name, re_name, sample_rna, sample_atac, tf_rep, peak_rep, tf_re_ba):
    """
    Get TF-RE score
    """
    tf_expr = sample_rna[tf_name]
    re_access = sample_atac[re_name]
    
    try:
        tf_vec = tf_rep.loc[tf_name].values
        re_vec = peak_rep.loc[re_name].values
        pcc = abs(pearsonr(tf_vec, re_vec)[0])
    except:
        pcc = 0
    
    try:
        ba_score = tf_re_ba.loc[re_name, tf_name]
    except:
        ba_score = 0
    
    return tf_expr * re_access * (pcc + ba_score)


def calculate_re_tg(re_name, tg_name, sample_rna, sample_atac, tg_re_df, gene_rep, peak_rep):
    """
    Get RE-TG score
    """
    tg_expr = sample_rna[tg_name]
    re_access = sample_atac[re_name]
    
    try:
        tg_vec = gene_rep.loc[tg_name].values
        re_vec = peak_rep.loc[re_name].values
        pcc = abs(pearsonr(tg_vec, re_vec)[0])
    except:
        pcc = 0
    
    try:
        re_tg_score = tg_re_df[(tg_re_df['genes'] == tg_name) & 
                              (tg_re_df['peaks'] == re_name)]['scores'].values[0]
    except:
        re_tg_score = 0
    
    return (re_tg_score+pcc) * re_access * tg_expr 


def calculate_tf_re_tg(tf_name, tg_name, sample_rna, sample_atac, tg_re_df, tf_rep, peak_rep, tf_re_ba, gene_rep):
    """
    Get TF-RE-TG score
    """
    associated_res = tg_re_df[tg_re_df['genes'] == tg_name]['peaks'].unique()
    
    total_score = 0
    for re_name in associated_res:
        try:
            if sample_atac[re_name] == 0:
                continue
        except:
            continue

        tf_re_score = calculate_tf_re(tf_name, re_name, sample_rna, sample_atac, tf_rep, peak_rep, tf_re_ba)
        if tf_re_score == 0:
            continue
        
        re_tg_score = calculate_re_tg(re_name, tg_name, sample_rna, sample_atac, tg_re_df, gene_rep, peak_rep)
        
        total_score += tf_re_score * re_tg_score
    
    return total_score


def calculate_all_tf_tg_scores(rna_mat, atac_mat, tg_re_df, tf_rep, peak_rep, tf_re_ba, gene_rep):
    """
    Get and save all samples TF-TG score
    """
    
    samples = rna_mat.columns
    tfs = tf_rep.index
    tgs = tg_re_df['genes'].unique()
    
    tf_tg_columns = [f"{tf}->{tg}" for tf in tfs for tg in tgs]
    
    final_results = pd.DataFrame(
        index=samples,
        columns=tf_tg_columns,
        dtype=float
    )
    
    for sample in tqdm(samples, desc="Processing cells"):
        sample_results = pd.DataFrame(index=tfs, columns=tgs, dtype=float)
        
        sample_rna = rna_mat[sample]
        sample_atac = atac_mat.loc[sample]
        
        for tf in tfs:
            try:
                if sample_rna[tf] == 0:
                    sample_results.loc[tf] = 0  
                    continue
            except:
                sample_results.loc[tf] = 0
                continue
            for tg in tgs:
                try:
                    if sample_rna[tg] == 0:
                        sample_results.loc[tf, tg] = 0
                        continue
                except:
                    sample_results.loc[tf, tg] = 0
                    continue
                
                sample_results.loc[tf, tg] = calculate_tf_re_tg(
                    tf, tg,  
                    sample_rna, sample_atac, tg_re_df, 
                    tf_rep, peak_rep, tf_re_ba, gene_rep
                )
        
        final_results.loc[sample] = sample_results.values.ravel()
    
    return final_results


def calculate_pcc_rec_tf(gene_rep, tf_rep, receptor_symbol, tf_symbol):
    """
    Get PCC(emb_rec, emb_tf)
    """
    if '_' in receptor_symbol:
        receptor_parts = receptor_symbol.split('_')
        pccs = []
        for part in receptor_parts:
            if part in gene_rep.index and tf_symbol in tf_rep.index:
                pcc, _ = pearsonr(gene_rep.loc[part], tf_rep.loc[tf_symbol])
                pccs.append(abs(pcc))
        return np.mean(pccs) if pccs else np.nan
    else:
        if receptor_symbol in gene_rep.index and tf_symbol in tf_rep.index:
            pcc, _ = pearsonr(gene_rep.loc[receptor_symbol], tf_rep.loc[tf_symbol])
            return abs(pcc)
        else:
            return np.nan                


def build_tf_tg_mapping(tg_re_df, tf_re_ba):
    """
    Build TF-TG dictonary, with TF-TG pair as key and common peaks as values
    """
    result = {}
    
    gene_peak_dict = {}
    for _, row in tg_re_df.iterrows():
        gene = row['genes']
        peak = row['peaks']
        if gene not in gene_peak_dict:
            gene_peak_dict[gene] = []
        gene_peak_dict[gene].append(peak)
    
    tf_peak_dict = {
        tf: tf_re_ba.index[tf_re_ba[tf].notna()].tolist()
        for tf in tf_re_ba.columns
    }
    
    gene_peak_sets = {gene: set(peaks) for gene, peaks in gene_peak_dict.items()}
    
    for tf, tf_peaks in tf_peak_dict.items():
        tf_peak_set = set(tf_peaks)
        for gene, gene_peak_set in gene_peak_sets.items():
            common_peaks = tf_peak_set & gene_peak_set
            if common_peaks:
                key = f"{tf}->{gene}"
                result[key] = list(common_peaks)
    
    return result


def generate_l_r_tf_pairs(l_r_df, r_tf_cellcall):
    '''
    Generate ligand-receptor-TF links based on CellChatDB and CellCallDB
    '''
    sub_r_tf_df = r_tf_cellcall[['Receptor_Symbol', 'TF_Symbol']] 
    sub_r_tf_df = sub_r_tf_df.drop_duplicates()

    r_tf_dict = {}
    for item in sub_r_tf_df['Receptor_Symbol'].tolist():
        if item not in r_tf_dict:
            r_tf_dict[item] = []
    
    for index, row in sub_r_tf_df.iterrows():
        r_tf_dict[row['Receptor_Symbol']].append(row['TF_Symbol'])

    l_lst = []
    r_lst = []
    f_lst = []

    for index, row in l_r_df.iterrows():
        if '_' in row['Receptor_Symbol']:
            r_items = row['Receptor_Symbol'].split('_')
            for item in r_items:
                if item in r_tf_dict:
                    for f_item in r_tf_dict[item]:
                        l_lst.append(row['Ligand_Symbol'])
                        r_lst.append(row['Receptor_Symbol'])
                        f_lst.append(f_item)
        else:
            if row['Receptor_Symbol'] in r_tf_dict:
                for item in r_tf_dict[row['Receptor_Symbol']]:
                    l_lst.append(row['Ligand_Symbol'])
                    r_lst.append(row['Receptor_Symbol'])
                    f_lst.append(item)

    l_r_tf_df = pd.DataFrame({'Ligand_Symbol': l_lst, 'Receptor_Symbol': r_lst, 'TF_Symbol': f_lst})
    l_r_tf_df = l_r_tf_df.drop_duplicates()
    l_r_tf_df = l_r_tf_df.reset_index(drop=True)
    
    return l_r_tf_df


def generate_l_r_tf_tg_pairs(l_r_tf_df, tf_tg_common_peaks):
    '''
    Generate ligand-receptor-TF-TG links
    '''
    l_lst = []
    r_lst = []
    f_lst = []
    g_lst = []
    for index, row in tqdm(l_r_tf_df.iterrows(), desc="Processing L-R-TF-TG pairs"):
        l = row['Ligand_Symbol']
        r = row['Receptor_Symbol']
        tf = row['TF_Symbol']
        
        matching_keys = [key for key in tf_tg_common_peaks.keys() if key.startswith(f"{tf}->")]
        if matching_keys:
            for key in matching_keys:
                tg = key.split('->')[1]
                l_lst.append(l)
                r_lst.append(r)
                f_lst.append(tf)
                g_lst.append(tg)
    L_R_TF_TG_df = pd.DataFrame({
        'Ligand_Symbol': l_lst,
        'Receptor_Symbol': r_lst,
        'TF_Symbol': f_lst,
        'TG_Symbol': g_lst
    })
    return L_R_TF_TG_df       
        

def calculate_r_tf_tg_cor(
    gene_rep: pd.DataFrame,
    tf_rep: pd.DataFrame,
    cell_rep: pd.DataFrame,
    receptors: List[str],
    tf_tg_pairs: List[str],
    reg_cell_results: Dict[str, csr_matrix],
    align_method: str = "pca",
    target_dim: int = 50
) -> Tuple[Dict[str, csr_matrix], csr_matrix]:
    """
    Get R-TF-TG correlation score in memory.

    No R_TF_TG_Cor files will be written.
    """

    cells = cell_rep.index.tolist()

    gene_index = {gene: idx for idx, gene in enumerate(gene_rep.index)}
    tf_index = {tf: idx for idx, tf in enumerate(tf_rep.index)}

    parsed_pairs = []
    for pair in tf_tg_pairs:
        tf, tg = pair.split("->")
        parsed_pairs.append((tf, tg, gene_index.get(tg, -1)))

    cell_arr = cell_rep.values
    gene_arr = gene_rep.values
    tf_arr = tf_rep.values

    d_cell = cell_arr.shape[1]
    d_gene = gene_arr.shape[1]
    d_tf = tf_arr.shape[1]

    print(f"Original dimensions: cell={d_cell}, gene={d_gene}, tf={d_tf}")

    if not (d_cell == d_gene == d_tf):
        print("Feature dimensions are inconsistent!")

        if align_method == "pca":
            from sklearn.decomposition import PCA

            new_dim = min(target_dim, d_cell, d_gene, d_tf)
            print(f"Applying PCA to align all representations to {new_dim} dimensions.")

            pca = PCA(n_components=new_dim)

            cell_arr = pca.fit_transform(cell_arr)
            gene_arr = pca.fit_transform(gene_arr)
            tf_arr = pca.fit_transform(tf_arr)

        elif align_method == "truncate":
            new_dim = min(d_cell, d_gene, d_tf)
            print(f"Truncating all representations to {new_dim} dimensions.")

            cell_arr = cell_arr[:, :new_dim]
            gene_arr = gene_arr[:, :new_dim]
            tf_arr = tf_arr[:, :new_dim]

        else:
            raise ValueError("align_method must be 'pca' or 'truncate'")
    else:
        print("Feature dimensions are already aligned. No processing needed.")

    print(f"Final aligned dimension: {cell_arr.shape[1]}")

    print("Precomputing PCC matrices...")
    cell_gene_pcc_matrix = 1 - cdist(cell_arr, gene_arr, metric='correlation')
    cell_tf_pcc_matrix = 1 - cdist(cell_arr, tf_arr, metric='correlation')

    cell_gene_pcc_matrix = np.abs(cell_gene_pcc_matrix)
    cell_tf_pcc_matrix = np.abs(cell_tf_pcc_matrix)

    cell_results = {}
    combined_rows = []

    for cell_idx, cell in enumerate(tqdm(cells, desc="Processing R-TF-TG correlation scores")):
        if cell not in reg_cell_results:
            continue

        reg_sparse = reg_cell_results[cell]
        reg_coo = reg_sparse.tocoo()

        cell_data = np.zeros((len(receptors), len(tf_tg_pairs)))

        for rec_idx, pair_idx, reg_val in zip(reg_coo.row, reg_coo.col, reg_coo.data):
            receptor = receptors[rec_idx]
            tf, tg, tg_idx = parsed_pairs[pair_idx]

            if '_' in receptor:
                items = receptor.split('_')
                item_pccs = []

                for item in items:
                    if item in gene_index:
                        item_pccs.append(cell_gene_pcc_matrix[cell_idx, gene_index[item]])

                rec_pcc = np.mean(item_pccs) if item_pccs else 0
            else:
                rec_pcc = (
                    cell_gene_pcc_matrix[cell_idx, gene_index[receptor]]
                    if receptor in gene_index
                    else 0
                )

            tf_pcc = (
                cell_tf_pcc_matrix[cell_idx, tf_index[tf]]
                if tf in tf_index
                else 0
            )

            tg_pcc = (
                cell_gene_pcc_matrix[cell_idx, tg_idx]
                if tg_idx != -1
                else 0
            )

            cell_data[rec_idx, pair_idx] = rec_pcc * tf_pcc * tg_pcc

        cell_sparse = csr_matrix(cell_data)
        cell_results[cell] = cell_sparse
        combined_rows.append(cell_sparse.reshape(1, -1))

    combined_sparse = vstack(combined_rows)

    return cell_results, combined_sparse


def calculate_r_tf_tg_strength(
    cell_rep,
    cor_cell_results,
    reg_cell_results,
    receptors,
    tf_tg_pairs,
    output_dir
):
    """
    Combine regulation and correlation scores in memory.

    Only save final combined R-TF-TG matrix and metadata.
    No per-cell npz files are saved.
    """

    os.makedirs(output_dir, exist_ok=True)

    cells = cell_rep.index.tolist()

    cell_results = {}
    combined_rows = []
    valid_cells = []

    for cell in tqdm(cells, desc="Calculating final R-TF-TG strength"):
        if cell not in cor_cell_results or cell not in reg_cell_results:
            continue

        cor_mat = cor_cell_results[cell]
        reg_mat = reg_cell_results[cell]

        total_mat = cor_mat.multiply(reg_mat)
        cell_results[cell] = total_mat

        combined_rows.append(total_mat.reshape(1, -1))
        valid_cells.append(cell)

    combined_sparse = vstack(combined_rows)

    save_npz(f"{output_dir}/combined_results.npz", combined_sparse)

    with open(f"{output_dir}/combined_row_names.json", "w") as f:
        json.dump(valid_cells, f)

    with open(f"{output_dir}/combined_col_names.json", "w") as f:
        json.dump([f"{rec}->{pair}" for rec in receptors for pair in tf_tg_pairs], f)

    print(f"Generated R-TF-TG combined matrix saved to: {output_dir}/combined_results.npz")
    print(f"Row names saved to: {output_dir}/combined_row_names.json")
    print(f"Column names saved to: {output_dir}/combined_col_names.json")

    return cell_results, combined_sparse



def calculate_r_tf_tg_reg(
    cell_rep: pd.DataFrame,
    tf_tg_score_df: pd.DataFrame,
    rec_tf_pcc: pd.DataFrame,
    rna_mat: pd.DataFrame
) -> Tuple[Dict[str, csr_matrix], csr_matrix]:
    """
    Get receptor-tf-tg regulation score for each cell, save as sparse format
    """

    assert tf_tg_score_df.index.isin(cell_rep.index).all(), "Cell names mismatch"
    assert {"Receptor_Symbol", "TF_Symbol"}.issubset(rec_tf_pcc.columns), "rec_tf_pcc missing necessary columns"

    def get_receptor_expression(receptor: str, cell: str) -> float:
        if '_' in receptor:
            parts = receptor.split('_')
            exprs = [rna_mat.loc[p, cell] if p in rna_mat.index else 0 for p in parts]
            return np.mean(exprs)
        return rna_mat.loc[receptor, cell] if receptor in rna_mat.index else 0

    rec_tf_map = rec_tf_pcc.groupby("Receptor_Symbol")["TF_Symbol"].agg(set).to_dict()

    tf_to_pairs = defaultdict(list)
    for pair in tf_tg_score_df.columns:
        tf = pair.split("->")[0]
        tf_to_pairs[tf].append(pair)

    pcc_map = rec_tf_pcc.set_index(["Receptor_Symbol", "TF_Symbol"])["scores"].to_dict()

    all_receptors = list(rec_tf_map.keys())
    all_tf_tg_pairs = tf_tg_score_df.columns.tolist()
    cells = tf_tg_score_df.index.tolist()

    cell_results = {}
    combined_rows = []

    for cell in tqdm(cells, desc="Processing R-TF-TG regulation scores"):
        cell_scores = tf_tg_score_df.loc[cell]
        cell_data = np.zeros((len(all_receptors), len(all_tf_tg_pairs)))

        for rec_idx, receptor in enumerate(all_receptors):
            rec_exp = get_receptor_expression(receptor, cell)

            if rec_exp == 0:
                continue

            for tf in rec_tf_map.get(receptor, set()):
                if tf not in tf_to_pairs:
                    continue

                pcc = pcc_map.get((receptor, tf), 0)

                pair_indices = [
                    tf_tg_score_df.columns.get_loc(p)
                    for p in tf_to_pairs[tf]
                ]

                cell_data[rec_idx, pair_indices] = (
                    rec_exp * pcc * cell_scores.iloc[pair_indices].values
                )

        cell_sparse = csr_matrix(cell_data)
        cell_results[cell] = cell_sparse

        combined_rows.append(cell_sparse.reshape(1, -1))

    combined_sparse = vstack(combined_rows)

    return cell_results, combined_sparse, all_receptors, all_tf_tg_pairs, cells


def run_intra_strength_pipeline(
    base_path,
    rna_mat_minmax,
    atac_mat_minmax,
    tg_re_df,
    tf_rep,
    peak_rep,
    tf_re_ba,
    gene_rep,
    cell_rep_aligned,
    L_R_TF_TG_df
):
    """
    Run intracellular R-TF-TG strength pipeline.

    Intermediate TF-TG, R-TF-TG_Reg, and R-TF-TG_Cor results are passed in memory.
    Only final R-TF-TG results are saved to:
        base_path + 'CCC/R_TF_TG/'
    """

    print("Step 1/5: Calculating TF-TG scores ...")

    tf_tg_scores = calculate_all_tf_tg_scores(
        rna_mat=rna_mat_minmax,
        atac_mat=atac_mat_minmax,
        tg_re_df=tg_re_df,
        tf_rep=tf_rep,
        peak_rep=peak_rep,
        tf_re_ba=tf_re_ba,
        gene_rep=gene_rep
    )

    print(f"TF-TG scores calculated. Shape: {tf_tg_scores.shape}")

    print("Step 2/5: Filtering non-zero TF-TG scores...")
    tf_tg_scores_df = tf_tg_scores.loc[:, (tf_tg_scores != 0).any()]
    print(f"Non-zero TF-TG score matrix shape: {tf_tg_scores_df.shape}")

    print("Step 3/5: Calculating Receptor-TF PCC scores ...")

    l_r_tf_df = L_R_TF_TG_df[
        ['Ligand_Symbol', 'Receptor_Symbol', 'TF_Symbol']
    ].drop_duplicates()

    rec_tf_df = l_r_tf_df[
        ['Receptor_Symbol', 'TF_Symbol']
    ].drop_duplicates().reset_index(drop=True)

    rec_tf_pcc = rec_tf_df.copy()

    tqdm.pandas(desc="Calculating Receptor-TF PCC")
    rec_tf_pcc['scores'] = rec_tf_pcc.progress_apply(
        lambda row: calculate_pcc_rec_tf(
            gene_rep,
            tf_rep,
            row['Receptor_Symbol'],
            row['TF_Symbol']
        ),
        axis=1
    )

    rec_tf_pcc = rec_tf_pcc.fillna(0)

    print(f"Receptor-TF PCC calculated. Shape: {rec_tf_pcc.shape}")

    print("Step 4/5: Calculating R-TF-TG regulation scores ...")

    (
        cell_results_reg,
        combined_results_reg,
        global_row_names,
        global_col_names,
        global_cell_names
    ) = calculate_r_tf_tg_reg(
        cell_rep=cell_rep_aligned,
        tf_tg_score_df=tf_tg_scores_df,
        rec_tf_pcc=rec_tf_pcc,
        rna_mat=rna_mat_minmax
    )

    print("R-TF-TG regulation scores calculated.")
    print(f"Number of receptors: {len(global_row_names)}")
    print(f"Number of TF-TG pairs: {len(global_col_names)}")

    print("Step 5/5: Calculating R-TF-TG correlation scores...")

    cell_results_cor, combined_cor = calculate_r_tf_tg_cor(
        gene_rep=gene_rep,
        tf_rep=tf_rep,
        cell_rep=cell_rep_aligned,
        receptors=global_row_names,
        tf_tg_pairs=global_col_names,
        reg_cell_results=cell_results_reg
    )

    print("R-TF-TG correlation scores calculated.")

    print("Combining regulation and correlation scores into final R-TF-TG strength...")

    final_output_dir = base_path + "CCC/R_TF_TG"

    cell_results_tol, combined_tol = calculate_r_tf_tg_strength(
        cell_rep=cell_rep_aligned,
        cor_cell_results=cell_results_cor,
        reg_cell_results=cell_results_reg,
        receptors=global_row_names,
        tf_tg_pairs=global_col_names,
        output_dir=final_output_dir
    )

    print("R-TF-TG strength calculation completed.")
    print(f"Final R-TF-TG results saved to: {final_output_dir}")

    return {
        "tf_tg_scores": tf_tg_scores,
        "tf_tg_scores_df": tf_tg_scores_df,
        "rec_tf_pcc": rec_tf_pcc,
        "cell_results_reg": cell_results_reg,
        "combined_results_reg": combined_results_reg,
        "cell_results_cor": cell_results_cor,
        "combined_cor": combined_cor,
        "cell_results_tol": cell_results_tol,
        "combined_tol": combined_tol,
        "global_row_names": global_row_names,
        "global_col_names": global_col_names,
        "global_cell_names": global_cell_names,
    }


def calculate_path_strength(
    l_r_tf_tg_df: pd.DataFrame,
    combined_npz_path: str,
    global_row_names_path: str,
    global_col_names_path: str,
    ccc_lrp_df: pd.DataFrame,
    output_dir: str = "ligand_cascade_results"
) -> None:
    """
    Get ligand-receptor-tf-tg score, save as signaling transduction response score for ligands
    """
    os.makedirs(output_dir, exist_ok=True)
    
    print("Loading data...")
    try:
        combined_sparse = load_npz(combined_npz_path).tocsc()
        with open(global_row_names_path, 'r') as f:
            cell_names = json.load(f)
        with open(global_col_names_path, 'r') as f:
            r_tf_tg_pairs = json.load(f)

    except Exception as e:
        print(f"Error loading data: {e}")
        return
    print("Data loaded successfully")

    r_tf_tg_to_col = {pair: idx for idx, pair in enumerate(r_tf_tg_pairs)}

    print("Identifying zero L-R pairs...")
    zero_lr_pairs = set()
    for col in ccc_lrp_df.columns:
        if np.all(ccc_lrp_df[col] == 0):
            zero_lr_pairs.add(col)
    print(f"Found {len(zero_lr_pairs)} zero L-R pairs to skip")

    ligands = l_r_tf_tg_df['Ligand_Symbol'].unique()
    
    for ligand in tqdm(ligands, desc="Processing ligands"):
        ligand_subdf = l_r_tf_tg_df[l_r_tf_tg_df['Ligand_Symbol'] == ligand]
        result_data = {}
        
        for _, row in ligand_subdf.iterrows():
            receptor = row['Receptor_Symbol']
            tf = row['TF_Symbol']
            tg = row['TG_Symbol']
            l_r_pair = f"{ligand}->{receptor}"
            r_tf_tg_pair = f"{receptor}->{tf}->{tg}"
            
            if l_r_pair in zero_lr_pairs:
                continue
                
            if l_r_pair not in ccc_lrp_df.columns:
                continue
                
            if r_tf_tg_pair not in r_tf_tg_to_col:
                continue
                
            col_idx = r_tf_tg_to_col[r_tf_tg_pair]
            
            inter_signal = ccc_lrp_df[l_r_pair].values  
            intra_signal = combined_sparse[:, col_idx].toarray().flatten()  
            
            total_signal = inter_signal * intra_signal
            pathway = f"{ligand}->{receptor}->{tf}->{tg}"
            result_data[pathway] = total_signal
            
        if result_data:
            result_df = pd.DataFrame(result_data, index=cell_names)
            result_df.to_csv(f"{output_dir}/{ligand}.csv", index=True)
    
    print(f"Processing completed. Results saved to {output_dir}")

    
    
def calculate_path_strength_by_tg(
    l_r_tf_tg_df: pd.DataFrame,
    combined_npz_path: str,
    global_row_names_path: str,
    global_col_names_path: str,
    ccc_lrp_df: pd.DataFrame,
    output_dir: str = "TG_cascade_results"
) -> None:
    """
    Get ligand-receptor-tf-tg score, save as signaling transduction response score for TGs
    """
    os.makedirs(output_dir, exist_ok=True)

    print("Loading data...")
    combined_sparse = load_npz(combined_npz_path).tocsc()
    with open(global_row_names_path, 'r') as f:
        cell_names = json.load(f)
    with open(global_col_names_path, 'r') as f:
        r_tf_tg_pairs = json.load(f)

    r_tf_tg_to_col = {pair: idx for idx, pair in enumerate(r_tf_tg_pairs)}
    
    l_r_pairs = ccc_lrp_df.columns

    print("Identifying zero L-R pairs...")
    zero_lr_pairs = set()
    for col in ccc_lrp_df.columns:
        if np.all(ccc_lrp_df[col] == 0):
            zero_lr_pairs.add(col)
    print(f"Found {len(zero_lr_pairs)} zero L-R pairs to skip")

    all_tgs = l_r_tf_tg_df["TG_Symbol"].unique()
    for tg in tqdm(all_tgs, desc="Processing TGs"):
        tg_subset = l_r_tf_tg_df[l_r_tf_tg_df["TG_Symbol"] == tg]
        tg_data = {}

        for _, row in tg_subset.iterrows():
            ligand = row["Ligand_Symbol"]
            receptor = row["Receptor_Symbol"]
            tf = row["TF_Symbol"]
            l_r_pair = f"{ligand}->{receptor}"
            r_tf_tg_pair = f"{receptor}->{tf}->{tg}"

            if l_r_pair in zero_lr_pairs:
                continue

            if l_r_pair not in l_r_pairs or r_tf_tg_pair not in r_tf_tg_to_col:
                continue

            l_r_signal = ccc_lrp_df[l_r_pair].values
            r_tf_tg_col = r_tf_tg_to_col[r_tf_tg_pair]
            r_tf_tg_signal = combined_sparse[:, r_tf_tg_col].toarray().flatten()  
            total_signal = l_r_signal * r_tf_tg_signal  

            path = f"{ligand}->{receptor}->{tf}->{tg}"
            tg_data[path] = total_signal

        if tg_data:
            tg_df = pd.DataFrame(tg_data, index=cell_names)
            tg_df.to_csv(os.path.join(output_dir, f"{tg}.csv"), index=True)

    print(f"All TG networks saved to {output_dir}")



def generate_background_path_strength(
    l_r_tf_tg_df: pd.DataFrame,
    combined_npz_path: str,
    global_row_names_path: str,
    global_col_names_path: str,
    ccc_lrp_df: pd.DataFrame,
    output_dir: str = "random_ligand_cascade_results",
    random_seed: int = 42,
    background_number: int = 10
) -> None:
    """
    Generate background data
    """
    os.makedirs(output_dir, exist_ok=True)
    
    print("Loading data...")
    try:
        original_sparse = load_npz(combined_npz_path).tocsc()
        with open(global_row_names_path, 'r') as f:
            cell_names = json.load(f)
        with open(global_col_names_path, 'r') as f:
            r_tf_tg_pairs = json.load(f)

    except Exception as e:
        print(f"Error loading data: {e}")
        return
    print("Data loaded successfully")
    
    final_cell_names = cell_names * background_number
    print("Final cell names length:", len(final_cell_names))
    
    print("Generating background data by row permutation...")
    np.random.seed(random_seed) 
    nonzero_rows = np.unique(original_sparse.nonzero()[0])
    background_matrices = []

    for _ in range(background_number):
        new_nonzero_rows = np.random.choice(np.arange(original_sparse.shape[0]), size=len(nonzero_rows), replace=False)
        
        permuted_indices = np.arange(original_sparse.shape[0])
        permuted_indices[nonzero_rows] = new_nonzero_rows
        
        background_sparse = csc_matrix(
            (original_sparse.data, 
            permuted_indices[original_sparse.indices], 
            original_sparse.indptr),
            shape=original_sparse.shape
        )
        
        background_matrices.append(background_sparse)

    final_background_sparse = vstack(background_matrices)

    print("Final background sparse matrix shape:", final_background_sparse.shape)

    r_tf_tg_to_col = {pair: idx for idx, pair in enumerate(r_tf_tg_pairs)}

    print("Identifying zero L-R pairs...")
    zero_lr_pairs = set()
    for col in ccc_lrp_df.columns:
        if np.all(ccc_lrp_df[col] == 0):
            zero_lr_pairs.add(col)
    print(f"Found {len(zero_lr_pairs)} zero L-R pairs to skip")

    ligands = l_r_tf_tg_df['Ligand_Symbol'].unique()
    
    for ligand in tqdm(ligands, desc="Processing ligands"):
        ligand_subdf = l_r_tf_tg_df[l_r_tf_tg_df['Ligand_Symbol'] == ligand]
        result_data = {}
        
        for _, row in ligand_subdf.iterrows():
            receptor = row['Receptor_Symbol']
            tf = row['TF_Symbol']
            tg = row['TG_Symbol']
            l_r_pair = f"{ligand}->{receptor}"
            r_tf_tg_pair = f"{receptor}->{tf}->{tg}"
            
            if l_r_pair in zero_lr_pairs:
                continue
                
            if l_r_pair not in ccc_lrp_df.columns:
                continue
                
            if r_tf_tg_pair not in r_tf_tg_to_col:
                continue
                
            col_idx = r_tf_tg_to_col[r_tf_tg_pair]

            inter_signal = ccc_lrp_df[l_r_pair].values  
            intra_signal = final_background_sparse[:, col_idx].toarray().flatten()  
            
            total_signal = inter_signal * intra_signal
            pathway = f"{ligand}->{receptor}->{tf}->{tg}"
            result_data[pathway] = total_signal
        
        if result_data:
            result_df = pd.DataFrame(result_data, index=final_cell_names)
            result_df.to_csv(f"{output_dir}/{ligand}.csv", index=True)
    
    print(f"Processing completed. Results saved to {output_dir}")



def generate_background_path_strength_parallel(
    l_r_tf_tg_df: pd.DataFrame,
    combined_npz_path: str,
    global_row_names_path: str,
    global_col_names_path: str,
    ccc_lrp_df: pd.DataFrame,
    output_dir: str = "random_ligand_cascade_results",
    random_seed: int = 42,
    n_processes: int = None,
    background_number: int = 10,
) -> None:
    """
    Generate background data by parallel
    """
    os.makedirs(output_dir, exist_ok=True)
    
    print("Loading data...")
    try:
        original_sparse = load_npz(combined_npz_path).tocsc()
        with open(global_row_names_path, 'r') as f:
            cell_names = json.load(f)
        with open(global_col_names_path, 'r') as f:
            r_tf_tg_pairs = json.load(f)

    except Exception as e:
        print(f"Error loading data: {e}")
        return
    print("Data loaded successfully")
    
    final_cell_names = cell_names * background_number
    print("Final cell names length:", len(final_cell_names))
    
    print("Generating background data by row permutation...")
    np.random.seed(random_seed) 
    nonzero_rows = np.unique(original_sparse.nonzero()[0])
    background_matrices = []

    for _ in range(background_number):
        new_nonzero_rows = np.random.choice(np.arange(original_sparse.shape[0]), size=len(nonzero_rows), replace=False)
        permuted_indices = np.arange(original_sparse.shape[0])
        permuted_indices[nonzero_rows] = new_nonzero_rows
        
        background_sparse = csc_matrix(
            (original_sparse.data, 
            permuted_indices[original_sparse.indices], 
            original_sparse.indptr),
            shape=original_sparse.shape
        )
        background_matrices.append(background_sparse)

    final_background_sparse = vstack(background_matrices)
    print("Final background sparse matrix shape:", final_background_sparse.shape)

    r_tf_tg_to_col = {pair: idx for idx, pair in enumerate(r_tf_tg_pairs)}

    print("Identifying zero L-R pairs...")
    zero_lr_pairs = set()
    for col in ccc_lrp_df.columns:
        if np.all(ccc_lrp_df[col] == 0):
            zero_lr_pairs.add(col)
    print(f"Found {len(zero_lr_pairs)} zero L-R pairs to skip")

    ligands = l_r_tf_tg_df['Ligand_Symbol'].unique()
    
    process_ligand_partial = partial(
        _process_single_ligand,
        l_r_tf_tg_df=l_r_tf_tg_df,
        ccc_lrp_df=ccc_lrp_df,
        r_tf_tg_to_col=r_tf_tg_to_col,
        zero_lr_pairs=zero_lr_pairs,
        final_background_sparse=final_background_sparse,
        final_cell_names=final_cell_names,
        output_dir=output_dir
    )
    
    if n_processes is None:
        n_processes = multiprocessing.cpu_count() - 1  
    
    print(f"Starting parallel processing with {n_processes} processes...")
    with multiprocessing.Pool(processes=n_processes) as pool:
        pool.map(process_ligand_partial, ligands)
    
    print(f"Processing completed. Results saved to {output_dir}")

def _process_single_ligand(
    ligand: str,
    l_r_tf_tg_df: pd.DataFrame,
    ccc_lrp_df: pd.DataFrame,
    r_tf_tg_to_col: dict,
    zero_lr_pairs: set,
    final_background_sparse: csc_matrix,
    final_cell_names: list,
    output_dir: str
) -> None:
    ligand_subdf = l_r_tf_tg_df[l_r_tf_tg_df['Ligand_Symbol'] == ligand]
    result_data = {}
    
    for _, row in ligand_subdf.iterrows():
        receptor = row['Receptor_Symbol']
        tf = row['TF_Symbol']
        tg = row['TG_Symbol']
        l_r_pair = f"{ligand}->{receptor}"
        r_tf_tg_pair = f"{receptor}->{tf}->{tg}"
        
        if l_r_pair in zero_lr_pairs:
            continue
        if l_r_pair not in ccc_lrp_df.columns:
            continue
        if r_tf_tg_pair not in r_tf_tg_to_col:
            continue
            
        col_idx = r_tf_tg_to_col[r_tf_tg_pair]
        inter_signal = ccc_lrp_df[l_r_pair].values
        intra_signal = final_background_sparse[:, col_idx].toarray().flatten()
        total_signal = inter_signal * intra_signal
        pathway = f"{ligand}->{receptor}->{tf}->{tg}"
        result_data[pathway] = total_signal
    
    if result_data:
        result_df = pd.DataFrame(result_data, index=final_cell_names)
        result_df.to_csv(f"{output_dir}/{ligand}.csv", index=True)




def generate_background_path_strength_by_tg(
    l_r_tf_tg_df: pd.DataFrame,
    combined_npz_path: str,
    global_row_names_path: str,
    global_col_names_path: str,
    ccc_lrp_df: pd.DataFrame,
    output_dir: str = "random_TG_cascade_results",
    random_seed: int = 42,
    background_number: int = 10
) -> None:
    """
    Generate background data grouped by TG through permutation
    """
    os.makedirs(output_dir, exist_ok=True)
    
    print("Loading data...")
    try:
        original_sparse = load_npz(combined_npz_path).tocsc()
        with open(global_row_names_path, 'r') as f:
            cell_names = json.load(f)
        with open(global_col_names_path, 'r') as f:
            r_tf_tg_pairs = json.load(f)

    except Exception as e:
        print(f"Error loading data: {e}")
        return
    print("Data loaded successfully")

    print("Generating background matrix by row permutation...")
    np.random.seed(random_seed)

    nonzero_rows = np.unique(original_sparse.nonzero()[0])
    background_matrices = []

    for _ in range(background_number):
        new_nonzero_rows = np.random.choice(
            np.arange(original_sparse.shape[0]),
            size=len(nonzero_rows),
            replace=False,
        )

        permuted_indices = np.arange(original_sparse.shape[0])
        permuted_indices[nonzero_rows] = new_nonzero_rows

        background_sparse = csc_matrix(
            (
                original_sparse.data,
                permuted_indices[original_sparse.indices],
                original_sparse.indptr,
            ),
            shape=original_sparse.shape,
        )

        background_matrices.append(background_sparse)

    background_sparse = vstack(background_matrices)
    cell_names = cell_names * background_number

    r_tf_tg_to_col = {pair: idx for idx, pair in enumerate(r_tf_tg_pairs)}
    
    l_r_pairs = ccc_lrp_df.columns

    print("Identifying zero L-R pairs...")
    zero_lr_pairs = set()
    for col in ccc_lrp_df.columns:
        if np.all(ccc_lrp_df[col] == 0):
            zero_lr_pairs.add(col)
    print(f"Found {len(zero_lr_pairs)} zero L-R pairs to skip")

    all_tgs = l_r_tf_tg_df["TG_Symbol"].unique()
    
    for tg in tqdm(all_tgs, desc="Processing TGs (background)"):
        tg_subset = l_r_tf_tg_df[l_r_tf_tg_df["TG_Symbol"] == tg]
        tg_data = {}

        for _, row in tg_subset.iterrows():
            ligand = row["Ligand_Symbol"]
            receptor = row["Receptor_Symbol"]
            tf = row["TF_Symbol"]
            l_r_pair = f"{ligand}->{receptor}"
            r_tf_tg_pair = f"{receptor}->{tf}->{tg}"

            if l_r_pair in zero_lr_pairs:
                continue

            if l_r_pair not in l_r_pairs or r_tf_tg_pair not in r_tf_tg_to_col:
                continue

            l_r_signal = ccc_lrp_df[l_r_pair].values  
            r_tf_tg_col = r_tf_tg_to_col[r_tf_tg_pair]
            r_tf_tg_signal = background_sparse[:, r_tf_tg_col].toarray().flatten()  
            total_signal = l_r_signal * r_tf_tg_signal  

            path = f"{ligand}->{receptor}->{tf}->{tg}"
            tg_data[path] = total_signal

        if tg_data:
            tg_df = pd.DataFrame(tg_data, index=cell_names)
            tg_df.to_csv(os.path.join(output_dir, f"{tg}.csv"), index=True)

    print(f"Background data generation completed. Results saved to {output_dir}")
    


def generate_background_path_strength_by_tg_parallel(
    l_r_tf_tg_df: pd.DataFrame,
    combined_npz_path: str,
    global_row_names_path: str,
    global_col_names_path: str,
    ccc_lrp_df: pd.DataFrame,
    output_dir: str = "random_TG_cascade_results",
    random_seed: int = 42,
    background_number: int = 10,
    n_processes: int = None
) -> None:

    os.makedirs(output_dir, exist_ok=True)
    
    print("Loading data...")
    try:
        original_sparse = load_npz(combined_npz_path).tocsc()
        with open(global_row_names_path, 'r') as f:
            cell_names = json.load(f)
        with open(global_col_names_path, 'r') as f:
            r_tf_tg_pairs = json.load(f)

    except Exception as e:
        print(f"Error loading data: {e}")
        return
    print("Data loaded successfully")
    
    final_cell_names = cell_names * background_number
    print("Final cell names length:", len(final_cell_names))

    print("Generating background matrix by row permutation...")
    np.random.seed(random_seed)
    nonzero_rows = np.unique(original_sparse.nonzero()[0])
    background_matrices = []
    
    for _ in range(background_number):
        new_nonzero_rows = np.random.choice(np.arange(original_sparse.shape[0]), size=len(nonzero_rows), replace=False)
        permuted_indices = np.arange(original_sparse.shape[0])
        permuted_indices[nonzero_rows] = new_nonzero_rows
        
        background_sparse = csc_matrix(
            (original_sparse.data, 
            permuted_indices[original_sparse.indices], 
            original_sparse.indptr),
            shape=original_sparse.shape
        )
        background_matrices.append(background_sparse)

    final_background_sparse = vstack(background_matrices)
    print("Final background sparse matrix shape:", final_background_sparse.shape)

    r_tf_tg_to_col = {pair: idx for idx, pair in enumerate(r_tf_tg_pairs)}
    l_r_pairs = ccc_lrp_df.columns

    print("Identifying zero L-R pairs...")
    zero_lr_pairs = set()
    for col in ccc_lrp_df.columns:
        if np.all(ccc_lrp_df[col] == 0):
            zero_lr_pairs.add(col)
    print(f"Found {len(zero_lr_pairs)} zero L-R pairs to skip")

    all_tgs = l_r_tf_tg_df["TG_Symbol"].unique()
    
    process_tg_partial = partial(
        _process_single_tg_background,
        l_r_tf_tg_df=l_r_tf_tg_df,
        ccc_lrp_df=ccc_lrp_df,
        r_tf_tg_to_col=r_tf_tg_to_col,
        zero_lr_pairs=zero_lr_pairs,
        final_background_sparse=final_background_sparse,
        final_cell_names=final_cell_names,
        l_r_pairs=l_r_pairs,
        output_dir=output_dir
    )
    
    if n_processes is None:
        n_processes = multiprocessing.cpu_count() - 1
    
    print(f"Starting parallel processing with {n_processes} processes...")
    with multiprocessing.Pool(processes=n_processes) as pool:
        list(tqdm(
            pool.imap(process_tg_partial, all_tgs),
            total=len(all_tgs),
            desc="Processing TGs (background)"
        ))
        # pool.map(process_tg_partial, all_tgs)
    
    print(f"Background data generation completed. Results saved to {output_dir}")
    

def _process_single_tg_background(
    tg: str,
    l_r_tf_tg_df: pd.DataFrame,
    ccc_lrp_df: pd.DataFrame,
    r_tf_tg_to_col: dict,
    zero_lr_pairs: set,
    final_background_sparse: csc_matrix,
    final_cell_names: list,
    l_r_pairs: list,
    output_dir: str
) -> None:
    tg_subset = l_r_tf_tg_df[l_r_tf_tg_df["TG_Symbol"] == tg]
    tg_data = {}

    for _, row in tg_subset.iterrows():
        ligand = row["Ligand_Symbol"]
        receptor = row["Receptor_Symbol"]
        tf = row["TF_Symbol"]
        l_r_pair = f"{ligand}->{receptor}"
        r_tf_tg_pair = f"{receptor}->{tf}->{tg}"

        if l_r_pair in zero_lr_pairs:
            continue
        if l_r_pair not in l_r_pairs or r_tf_tg_pair not in r_tf_tg_to_col:
            continue

        l_r_signal = ccc_lrp_df[l_r_pair].values
        r_tf_tg_col = r_tf_tg_to_col[r_tf_tg_pair]
        r_tf_tg_signal = final_background_sparse[:, r_tf_tg_col].toarray().flatten()
        total_signal = l_r_signal * r_tf_tg_signal

        path = f"{ligand}->{receptor}->{tf}->{tg}"
        tg_data[path] = total_signal

    if tg_data:
        tg_df = pd.DataFrame(tg_data, index=final_cell_names)
        tg_df.to_csv(os.path.join(output_dir, f"{tg}.csv"), index=True)
       


def load_background_inter(base_path, file_pattern="CCC_module_LRP_strength_run_*.txt"):
    file_paths = glob.glob(base_path + file_pattern)
    
    dfs = []
    for file in file_paths:
        df = pd.read_csv(file, sep='\t', index_col='Unnamed: 0')
        dfs.append(df)
    
    combined_df = pd.concat(dfs, ignore_index=False)
    return combined_df




def Identify_significant_lr_pairs(
    background_inter_df: pd.DataFrame,
    sample_inter_df: pd.DataFrame,
    z_critical: float = None,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """
    Identify the significant pairs (based on background and obsevered data to calculate Z-score, α=0.05, Z=1.645)
    """
    if z_critical is None:
        z_critical = norm.ppf(1 - alpha)
    
    combined_df = pd.concat([background_inter_df, sample_inter_df], axis=0)
    
    global_mean = combined_df.mean(axis=0)  
    global_std = combined_df.std(axis=0)    
    
    sample_zscore = (sample_inter_df - global_mean) / global_std  
    
    all_sample_results = []
    for sample_name, sample_data in tqdm(sample_inter_df.iterrows(), desc=f"Processing samples"):
        sample_zscore_row = sample_zscore.loc[sample_name]
        significant_mask = sample_zscore_row > z_critical  
        significant_pathways = sample_zscore_row[significant_mask].index.tolist()  
        
        sample_names = [sample_name] * len(significant_pathways)
        sample_zscores = sample_zscore_row[significant_mask].values  
        sample_interactions = sample_inter_df.loc[sample_name, significant_pathways].values  
        sample_results = pd.DataFrame({
            "Sample_Name": sample_names,
            "LR_Symbol": significant_pathways,
            "Inter_Score": sample_interactions,
            "Z_Score": sample_zscores
        })
        sample_results = sample_results.sort_values("Z_Score", ascending=False)  
        all_sample_results.append(sample_results)

    if len(all_sample_results) > 0:
        all_sample_results = pd.concat(all_sample_results, ignore_index=True)
    else:
        all_sample_results = pd.DataFrame(
            columns=["Sample_Name", "LR_Symbol", "Inter_Score", "Z_Score"]
        )

    
    return all_sample_results


def Identify_significant_paths(
    background_inter_df: pd.DataFrame,
    sample_inter_df: pd.DataFrame,
    output_path: str = "sc_Significant_LR.csv",
    z_critical: float = None,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """
    Identify the significant paths (based on background and obsevered data to calculate Z-score, α=0.05, Z=1.645)
    """
    if z_critical is None:
        z_critical = norm.ppf(1 - alpha)
    
    combined_df = pd.concat([background_inter_df, sample_inter_df], axis=0)
    
    global_mean = combined_df.mean(axis=0)  
    global_std = combined_df.std(axis=0)    
    
    sample_zscore = (sample_inter_df - global_mean) / global_std  
    
    all_sample_results = []

    for sample_name, sample_data in sample_inter_df.iterrows():
        sample_zscore_row = sample_zscore.loc[sample_name]
        significant_mask = sample_zscore_row > z_critical  
        significant_pathways = sample_zscore_row[significant_mask].index.tolist()  
        
        sample_names = [sample_name] * len(significant_pathways)
        sample_zscores = sample_zscore_row[significant_mask].values  
        sample_interactions = sample_inter_df.loc[sample_name, significant_pathways].values  
        sample_results = pd.DataFrame({
            "Sample_Name": sample_names,
            "Path_Symbol": significant_pathways,
            "Comm_Score": sample_interactions,
            "Z_Score": sample_zscores
        })
        sample_results = sample_results.sort_values("Z_Score", ascending=False)  
        all_sample_results.append(sample_results)
    if len(all_sample_results) > 0:
        all_sample_results = pd.concat(all_sample_results, ignore_index=True)
    else:
        all_sample_results = pd.DataFrame(
            columns=["Sample_Name", "Path_Symbol", "Comm_Score", "Z_Score"]
        )
    all_sample_results.to_csv(output_path, index=False)
    
    return all_sample_results



def Identify_significant_paths_by_gene_role(
    base_path,
    L_R_TF_TG_df,
    gene_role='Ligand_Symbol',
    background_dir=None,
    sample_dir=None,
    output_dir=None,
    z_critical=None,
    alpha=0.05
):
    """
    Identify significant L-R-TF-TG paths for each gene in a selected gene role.

    Parameters
    ----------
    base_path : str
        Base directory of the dataset.

    L_R_TF_TG_df : pd.DataFrame
        DataFrame containing L-R-TF-TG paths.

    gene_role : str
        Gene role used to group paths, e.g. 'Ligand_Symbol' or 'TG_Symbol'.

    background_dir : str or None
        Directory containing background cascade result files.
        If None, use base_path + 'CCC/L_R_TF_TG/random_ligand_cascade_results_parallel/'.

    sample_dir : str or None
        Directory containing sample cascade result files.
        If None, use base_path + 'CCC/L_R_TF_TG/ligand_cascade_results/'.

    output_dir : str or None
        Directory to save significant path results.
        If None, use base_path + 'CCC/Stats_results/'.

    z_critical : float or None
        Z-score threshold. If None, determined by alpha.

    alpha : float
        Significance level.

    Returns
    -------
    sig_path_dict : dict
        Dictionary of significant path DataFrames keyed by gene name.
    """
    import polars as pl

    valid_gene_roles = ['Ligand_Symbol', 'TG_Symbol']

    if gene_role not in valid_gene_roles:
        raise ValueError(
            f"Invalid gene_role: {gene_role}. "
            f"Please choose from {valid_gene_roles}."
        )

    if output_dir is None:
        if gene_role == 'Ligand_Symbol':
            output_dir = base_path + 'CCC/Stats_results_Lig/'
        elif gene_role == 'TG_Symbol':
            output_dir = base_path + 'CCC/Stats_results_TG/'

    os.makedirs(output_dir, exist_ok=True)

    print(f"Significant path results will be saved to: {output_dir}")

    if gene_role not in L_R_TF_TG_df.columns:
        raise ValueError(f"gene_role '{gene_role}' not found in L_R_TF_TG_df columns")

    if background_dir is None:
        background_dir = base_path + 'CCC/L_R_TF_TG/random_ligand_cascade_results/'

    if sample_dir is None:
        sample_dir = base_path + 'CCC/L_R_TF_TG/ligand_cascade_results/'


    print(f"Identifying significant paths by gene_role: {gene_role}")
    print(f"Background directory: {background_dir}")
    print(f"Output directory: {output_dir}")

    gene_interest_lst = L_R_TF_TG_df[gene_role].dropna().unique().tolist()

    sig_path_dict = {}

    for gene_item in tqdm(gene_interest_lst, desc=f"Processing {gene_role}"):
        background_file = background_dir + gene_item + '.csv'
        sample_file = sample_dir + gene_item + '.csv'
        output_path = output_dir + 'Significant_paths_' + gene_item + '.csv'

        if not os.path.exists(background_file) or not os.path.exists(sample_file):
            # print(f"Skipping {gene_item}: File not found")
            continue

        try:
            background_ccc_df = pl.read_csv(background_file)
            background_ccc_df = background_ccc_df.to_pandas().set_index(
                background_ccc_df.columns[0]
            )

            sample_ccc_df = pd.read_csv(
                sample_file,
                sep=',',
                index_col=0
            )

            sig_path_pair = Identify_significant_paths(
                background_inter_df=background_ccc_df,
                sample_inter_df=sample_ccc_df,
                output_path=output_path,
                z_critical=z_critical,
                alpha=alpha
            )

            sig_path_dict[gene_item] = sig_path_pair

        except Exception as e:
            print(f"Error processing {gene_item}: {str(e)}")
            continue

    print(f"Finished significant path identification for gene_role: {gene_role}")
    print(f"Successfully processed genes: {len(sig_path_dict)}")

    return sig_path_dict



def Identify_significant_paths_celltype_by_gene_role(
    base_path,
    L_R_TF_TG_df,
    celltype_df,
    gene_role='Ligand_Symbol',
    stats_dir=None,
    sample_dir=None,
    output_dir=None,
    agg_method='mean',
    volatile_threshold=0.1,
    volatile_method='ratio',
    min_cells_count=None
):
    """
    Identify significant L-R-TF-TG paths at cell-type level for each ligand or TG.

    Parameters
    ----------
    base_path : str
        Base directory of the dataset.

    L_R_TF_TG_df : pd.DataFrame
        DataFrame containing L-R-TF-TG paths.

    gene_role : str
        'Ligand_Symbol' or 'TG_Symbol'.

    celltype_df : pd.DataFrame or None
        Cell type annotation DataFrame. 

    stats_dir : str or None
        Directory containing Significant_paths_*.csv files.

    sample_dir : str or None
        Directory containing sample cascade result files.

    output_dir : str or None
        Directory to save cell-type-level significant path results.

    agg_method : str
        Aggregation method for cell-type-level scores.

    volatile_threshold : float
        Threshold for volatile path detection.

    volatile_method : str
        Method for volatile path detection, e.g. 'ratio', 'mad', 'mean', 'median'.

    Returns
    -------
    sig_path_ct_dict : dict
        Dictionary of cell-type-level significant path DataFrames keyed by gene name.
    """

    valid_gene_roles = ['Ligand_Symbol', 'TG_Symbol']

    if gene_role not in valid_gene_roles:
        raise ValueError(
            f"Invalid gene_role: {gene_role}. "
            f"Please choose from {valid_gene_roles}."
        )

    if gene_role not in L_R_TF_TG_df.columns:
        raise ValueError(f"gene_role '{gene_role}' not found in L_R_TF_TG_df columns")

    if celltype_df is not None:
        cell_clus = celltype_df.copy()
    else:
        raise ValueError("celltype_df must be provided as a DataFrame")

    if 'celltype' in cell_clus.columns and 'cell_type' not in cell_clus.columns:
        cell_clus = cell_clus.rename(columns={'celltype': 'cell_type'})

    if 'cell_type' not in cell_clus.columns:
        raise ValueError("celltype annotation must contain column 'cell_type'")

    if stats_dir is None:
        if gene_role == 'Ligand_Symbol':
            stats_dir = base_path + 'CCC/Stats_results_Lig/'
        elif gene_role == 'TG_Symbol':
            stats_dir = base_path + 'CCC/Stats_results_TG/'

    if sample_dir is None:
        if gene_role == 'Ligand_Symbol':
            sample_dir = base_path + 'CCC/L_R_TF_TG/ligand_cascade_results/'
        elif gene_role == 'TG_Symbol':
            sample_dir = base_path + 'CCC/L_R_TF_TG/TG_cascade_results/'

    if output_dir is None:
        if gene_role == 'Ligand_Symbol':
            output_dir = base_path + 'CCC/Stats_results_Lig/'
        elif gene_role == 'TG_Symbol':
            output_dir = base_path + 'CCC/Stats_results_TG/'

    os.makedirs(output_dir, exist_ok=True)

    print(f"Cell-type-level significant path results will be saved to: {output_dir}")

    gene_interest_lst = L_R_TF_TG_df[gene_role].dropna().unique().tolist()

    sig_path_ct_dict = {}

    for gene_item in tqdm(gene_interest_lst, desc=f"Processing {gene_role} at cell-type level"):
        sig_path_file = stats_dir + 'Significant_paths_' + gene_item + '.csv'
        sample_ccc_file = sample_dir + gene_item + '.csv'
        output_path = output_dir + 'Significant_paths_ct_' + gene_item + '.csv'

        if not os.path.exists(sig_path_file) or not os.path.exists(sample_ccc_file):
            # print(f"Skipping {gene_item}: Required files not found")
            continue

        try:
            sig_path_pair = pd.read_csv(
                sig_path_file,
                header=0,
                sep=","
            )

            sample_CCC_df = pd.read_csv(
                sample_ccc_file,
                sep=',',
                index_col=0
            )

            sig_path_pair_celltype = Identify_significant_paths_celltype(
                sig_path_pair,
                cell_clus,
                agg_method=agg_method
            )

            merged = sample_CCC_df.join(cell_clus)

            sample_CCC_ct_df = merged.groupby('cell_type').mean(numeric_only=True)
            sample_CCC_ct_df.index.name = None

            (
                vola_path_pair_celltype,
                vola_path_pair_celltype_vscore,
                vola_path_pair_celltype_bin,
                _
            ) = Identify_volatile_paths_celltype(
                sample_CCC_ct_df,
                threshold=volatile_threshold,
                method=volatile_method
            )

            sig_path_pair_celltype_concat = Identify_concat_paths_celltype(
                sig_path_pair_celltype,
                vola_path_pair_celltype,
                output_path
            )

            sig_path_ct_dict[gene_item] = sig_path_pair_celltype_concat

        except Exception as e:
            print(f"Error processing {gene_item}: {str(e)}")
            continue

    print(f"Finished cell-type-level significant path identification for gene_role: {gene_role}")
    print(f"Successfully processed genes: {len(sig_path_ct_dict)}")

    return sig_path_ct_dict


def Identify_significant_lr_pairs_celltype(sif_df, celltype, agg_method='mean'):
    if not isinstance(sif_df, pd.DataFrame) or not isinstance(celltype, pd.DataFrame):
        raise ValueError("inputs need pandas DataFrame")
    
    merged_df = sif_df.merge(
        celltype, 
        left_on='Sample_Name', 
        right_index=True, 
        how='left'  
    )
    
    if isinstance(agg_method, dict):
        result_df = merged_df.groupby(['LR_Symbol', 'cell_type']).agg(agg_method)
    else:
        result_df = merged_df.groupby(['LR_Symbol', 'cell_type']).agg({
            'Inter_Score': agg_method,
            'Z_Score': agg_method
        })
    
    result_df = result_df.reset_index()
    result_df.rename(columns={'cell_type': 'Cell_Type'}, inplace=True)
    
    return result_df



def Identify_significant_paths_celltype(sif_df, celltype, agg_method='mean'):
    if not isinstance(sif_df, pd.DataFrame) or not isinstance(celltype, pd.DataFrame):
        raise ValueError("inputs need pandas DataFrame")
    
    merged_df = sif_df.merge(
        celltype, 
        left_on='Sample_Name', 
        right_index=True, 
        how='left'  
    )
    
    if isinstance(agg_method, dict):
        result_df = merged_df.groupby(['Path_Symbol', 'cell_type']).agg(agg_method)
    else:
        result_df = merged_df.groupby(['Path_Symbol', 'cell_type']).agg({
            'Comm_Score': agg_method,
            'Z_Score': agg_method
        })
    
    result_df = result_df.reset_index()
    result_df.rename(columns={'cell_type': 'Cell_Type'}, inplace=True)
    
    return result_df



def mad_based_score(values):
    eps = 1e-8
    med = np.median(values)
    dev = abs(values - med)
    mad_val = mad(values)
    return dev / (1.4826 * mad_val + eps)

def Identify_volatile_lr_pairs_celltype(data, threshold=None, method='mad'):
    volatility_df = pd.DataFrame(
        index=data.index,
        columns=data.columns,
        dtype=float
    )
    outlier_report = {}

    for path in data.columns:
        values = data[path].values

        if method == 'median':
            scores = np.abs(values - np.median(values)) / np.median(values)
            volatility_df[path] = scores
            path_threshold = 0.3 if threshold is None else threshold
        elif method == 'mad':
            scores = mad_based_score(values)
            volatility_df[path] = scores
            path_threshold = 2.5 if threshold is None else threshold
        elif method == 'ratio':
            total = sum(values)
            if total == 0:
                scores = [0] * len(values)
            else:
                scores = [x/total for x in values]
            volatility_df[path] = scores
            path_threshold = 0.3 if threshold is None else threshold
        else:
            raise ValueError("method must be 'median' or 'mad'")

        outliers = volatility_df[path][volatility_df[path] > path_threshold]
        if not outliers.empty:
            outlier_report[path] = list(zip(outliers.index, outliers.values))
            
    volatility_bin = (volatility_df > path_threshold).astype(int)
    
    rows, cols = np.where(volatility_bin == 1)

    celltype_lst = volatility_bin.index[rows].tolist()
    lr_symbol_lst = volatility_bin.columns[cols].tolist()
    inter_score_lst = data.values[rows, cols].tolist()

    result_df = pd.DataFrame({
        'LR_Symbol': lr_symbol_lst,
        'Cell_Type': celltype_lst,
        'Inter_Score': inter_score_lst,
        'Z_Score': 2  
    })
    result_df = result_df.reset_index(drop=True)

    return result_df, volatility_df, volatility_bin, outlier_report



def Identify_concat_lr_pairs_celltype(sig_LR_pair_celltype,vola_LR_pair_celltype):
    merged = pd.merge(vola_LR_pair_celltype, 
                 sig_LR_pair_celltype[['LR_Symbol', 'Cell_Type']],
                 on=['LR_Symbol', 'Cell_Type'],
                 how='left',
                 indicator=True)

    to_add = merged[merged['_merge'] == 'left_only'].drop(columns='_merge')
    sig_LR_pair_celltype_updated = pd.concat([sig_LR_pair_celltype, to_add], ignore_index=True)
    sig_LR_pair_celltype_updated = sig_LR_pair_celltype_updated.sort_values(['LR_Symbol', 'Cell_Type'])
    sig_LR_pair_celltype_updated = sig_LR_pair_celltype_updated.reset_index(drop=True)
    
    return sig_LR_pair_celltype_updated



# def calculate_path_strength_cellwise(
#     l_r_tf_tg_df: pd.DataFrame,
#     combined_npz_path: str,
#     global_row_names_path: str,
#     global_col_names_path: str,
#     ccc_lrp_path: str,
#     output_dir: str = "cellwise_cascade_results"
# ) -> None:
#     os.makedirs(output_dir, exist_ok=True)
    
#     print("Loading data...")
#     try:
#         combined_sparse = load_npz(combined_npz_path).tocsc()
#         with open(global_row_names_path, 'r') as f:
#             cell_names = json.load(f)
#         with open(global_col_names_path, 'r') as f:
#             r_tf_tg_pairs = json.load(f)
#         ccc_lrp_df = pd.read_csv(ccc_lrp_path, sep='\t', index_col=0)
#     except Exception as e:
#         print(f"Error loading data: {e}")
#         return
#     print("Data loaded successfully")

#     r_tf_tg_to_col = {pair: idx for idx, pair in enumerate(r_tf_tg_pairs)}

#     print("Identifying zero L-R pairs...")
#     zero_lr_pairs = set()
#     for col in ccc_lrp_df.columns:
#         if np.all(ccc_lrp_df[col] == 0):
#             zero_lr_pairs.add(col)
#     print(f"Found {len(zero_lr_pairs)} zero L-R pairs to skip")

#     print("Processing all ligand-receptor-TF-TG paths...")
#     result_data = {}
        
#     for _, row in tqdm(l_r_tf_tg_df.iterrows(), total=len(l_r_tf_tg_df), desc="Calculating paths"):
#         ligand = row['Ligand_Symbol']
#         receptor = row['Receptor_Symbol']
#         tf = row['TF_Symbol']
#         tg = row['TG_Symbol']
#         l_r_pair = f"{ligand}->{receptor}"
#         r_tf_tg_pair = f"{receptor}->{tf}->{tg}"
#         path = f"{ligand}->{receptor}->{tf}->{tg}"
        
#         if l_r_pair in zero_lr_pairs:
#             continue
            
#         if l_r_pair not in ccc_lrp_df.columns:
#             continue
            
#         if r_tf_tg_pair not in r_tf_tg_to_col:
#             continue
            
#         col_idx = r_tf_tg_to_col[r_tf_tg_pair]

#         inter_signal = ccc_lrp_df[l_r_pair].values  
#         intra_signal = combined_sparse[:, col_idx].toarray().flatten()  
        
#         total_signal = inter_signal * intra_signal
#         result_data[path] = total_signal
        
#     if result_data:
#         result_df = pd.DataFrame(result_data, index=cell_names)
#         output_path = os.path.join(output_dir, "cellwise_cascade_results.csv")
#         result_df.to_csv(output_path, index=True)
#         print(f"Processing completed. Results saved to {output_path}")
#     else:
#         print("No valid ligand-receptor-TF-TG paths found.")




def generate_neighbor_ligand_expression_matrix(base_path, cell_names=None, repeat_times=1):
    print("Generating background expression data")

    nei_adj = pd.read_csv(base_path + 'CCC/Nei_adj.csv', index_col=None, header=None, sep="\t")
    rna_mat = pd.read_csv(base_path + 'CCC/expression_smooth.txt', header=0, index_col=0, sep="\t")

    result_mat = pd.DataFrame(index=rna_mat.index, columns=rna_mat.columns, dtype=float)

    for i, row in tqdm(nei_adj.iterrows(), desc="Processing rows", total=nei_adj.shape[0]):
        cell_name = rna_mat.columns[i]
        sender_idxs = row[1:].dropna().astype(int)

        if len(sender_idxs) == 0:
            result_mat[cell_name] = 0
        else:
            sender_idxs = sender_idxs - 1
            sender_expr = rna_mat.iloc[:, sender_idxs]
            mean_expr = sender_expr.mean(axis=1)
            result_mat[cell_name] = mean_expr.values

    result_mat_minmax = (result_mat - result_mat.min()) / (
        result_mat.max() - result_mat.min()
    )

    result_mat_minmax = result_mat_minmax.fillna(0)

    if repeat_times > 1:
        result_mat_minmax = pd.concat(
            [result_mat_minmax] * repeat_times,
            axis=1
        )

    if cell_names is not None:
        result_mat_minmax = result_mat_minmax[cell_names]

    print(f"Background expression matrix shape: {result_mat_minmax.shape}")

    return result_mat_minmax


def calculate_path_strength_cellwise_with_lexp(
    l_r_tf_tg_df: pd.DataFrame,
    combined_npz_path: str,
    global_row_names_path: str,
    global_col_names_path: str,
    ccc_lrp_path: str,
    base_path: str,
    output_dir: str = None,
    output_file: str = "cellwise_cascade_results.csv"
) -> None:

    os.makedirs(output_dir, exist_ok=True)
    
    print("Loading data...")
    try:
        combined_sparse = load_npz(combined_npz_path).tocsc()
        with open(global_row_names_path, 'r') as f:
            cell_names = json.load(f)
        with open(global_col_names_path, 'r') as f:
            r_tf_tg_pairs = json.load(f)
        ccc_lrp_df = pd.read_csv(ccc_lrp_path, sep='\t', index_col=0)
        expression_matrix = generate_neighbor_ligand_expression_matrix(
            base_path=base_path,
            cell_names=cell_names,
            repeat_times=1
        )

    except Exception as e:
        print(f"Error loading data: {e}")
        return
    print("Data loaded successfully")

    r_tf_tg_to_col = {pair: idx for idx, pair in enumerate(r_tf_tg_pairs)}

    print("Identifying zero L-R pairs...")
    zero_lr_pairs = set()
    for col in ccc_lrp_df.columns:
        if np.all(ccc_lrp_df[col] == 0):
            zero_lr_pairs.add(col)
    print(f"Found {len(zero_lr_pairs)} zero L-R pairs to skip")

    print("Processing all ligand-receptor-TF-TG paths...")
    result_data = {}
    
    for _, row in tqdm(l_r_tf_tg_df.iterrows(), total=len(l_r_tf_tg_df), desc="Calculating paths"):
        ligand = row['Ligand_Symbol']
        receptor = row['Receptor_Symbol']
        tf = row['TF_Symbol']
        tg = row['TG_Symbol']
        l_r_pair = f"{ligand}->{receptor}"
        r_tf_tg_pair = f"{receptor}->{tf}->{tg}"
        path = f"{ligand}->{receptor}->{tf}->{tg}"
        
        if l_r_pair in zero_lr_pairs:
            continue
            
        if l_r_pair not in ccc_lrp_df.columns:
            continue
            
        if r_tf_tg_pair not in r_tf_tg_to_col:
            continue
            
        if ligand not in expression_matrix.index:
            if '_' in ligand:
                ligand_components = ligand.split('_')
                available_components = [comp for comp in ligand_components if comp in expression_matrix.index]
                if not available_components:
                    print(f"Warning: Ligand {ligand} not found in expression matrix")
                    continue
                ligand_expression = expression_matrix.loc[available_components].mean(axis=0).values
                # print(f"Using average expression for ligand components: {ligand_components}")
            else:
                print(f"Warning: Ligand {ligand} not found in expression matrix")
                continue
        else:
            ligand_expression = expression_matrix.loc[ligand].values
            
        
        col_idx = r_tf_tg_to_col[r_tf_tg_pair]
        
        inter_signal = ccc_lrp_df[l_r_pair].values  
        intra_signal = combined_sparse[:, col_idx].toarray().flatten()  
        
        total_signal = inter_signal * intra_signal * ligand_expression
        result_data[path] = total_signal
    
    if result_data:
        result_df = pd.DataFrame(result_data, index=cell_names)
        output_path = os.path.join(output_dir+output_file)
        result_df.to_csv(output_path, index=True)
        print(f"Processing completed. Results saved to {output_path}")
    else:
        print("No valid ligand-receptor-TF-TG paths found.")




def generate_background_path_strength_cellwise(
    l_r_tf_tg_df: pd.DataFrame,
    combined_npz_path: str,
    global_row_names_path: str,
    global_col_names_path: str,
    ccc_lrp_path: str,
    output_dir: str = None,
    random_seed: int = 42
) -> None:

    os.makedirs(output_dir, exist_ok=True)
    
    print("Loading data...")
    try:
        original_sparse = load_npz(combined_npz_path).tocsc()
        with open(global_row_names_path, 'r') as f:
            cell_names = json.load(f)
        with open(global_col_names_path, 'r') as f:
            r_tf_tg_pairs = json.load(f)
        ccc_lrp_df = pd.read_csv(ccc_lrp_path, sep='\t', index_col=0)
    except Exception as e:
        print(f"Error loading data: {e}")
        return
    print("Data loaded successfully")
    
    final_cell_names = cell_names * 10
    print("Final cell names length:", len(final_cell_names))
    
    print("Generating background data by row permutation...")
    np.random.seed(random_seed) 
    nonzero_rows = np.unique(original_sparse.nonzero()[0])
    background_matrices = []

    for _ in range(10):
        new_nonzero_rows = np.random.choice(np.arange(original_sparse.shape[0]), size=len(nonzero_rows), replace=False)
        
        permuted_indices = np.arange(original_sparse.shape[0])
        permuted_indices[nonzero_rows] = new_nonzero_rows
        
        background_sparse = csc_matrix(
            (original_sparse.data, 
            permuted_indices[original_sparse.indices], 
            original_sparse.indptr),
            shape=original_sparse.shape
        )
        
        background_matrices.append(background_sparse)

    final_background_sparse = vstack(background_matrices)

    print("Final background sparse matrix shape:", final_background_sparse.shape)

    r_tf_tg_to_col = {pair: idx for idx, pair in enumerate(r_tf_tg_pairs)}

    print("Identifying zero L-R pairs...")
    zero_lr_pairs = set()
    for col in ccc_lrp_df.columns:
        if np.all(ccc_lrp_df[col] == 0):
            zero_lr_pairs.add(col)
    print(f"Found {len(zero_lr_pairs)} zero L-R pairs to skip")

    print("Processing all ligand-receptor-TF-TG paths on randomized background...")
    result_data = {}
        
    for _, row in tqdm(l_r_tf_tg_df.iterrows(), total=len(l_r_tf_tg_df), desc="Calculating background paths"):
        ligand = row['Ligand_Symbol']
        receptor = row['Receptor_Symbol']
        tf = row['TF_Symbol']
        tg = row['TG_Symbol']
        l_r_pair = f"{ligand}->{receptor}"
        r_tf_tg_pair = f"{receptor}->{tf}->{tg}"
        path = f"{ligand}->{receptor}->{tf}->{tg}"
        
        if l_r_pair in zero_lr_pairs:
            continue
            
        if l_r_pair not in ccc_lrp_df.columns:
            continue
            
        if r_tf_tg_pair not in r_tf_tg_to_col:
            continue
            
        col_idx = r_tf_tg_to_col[r_tf_tg_pair]
        
        inter_signal = ccc_lrp_df[l_r_pair].values  
        intra_signal = final_background_sparse[:, col_idx].toarray().flatten()  
        
        total_signal = inter_signal * intra_signal
        result_data[path] = total_signal
    
    if result_data:
        result_df = pd.DataFrame(result_data, index=final_cell_names)
        output_path = os.path.join(output_dir+"background_cellwise_cascade_results.csv")
        result_df.to_csv(output_path, index=True)
        print(f"Unified background result saved to: {output_path}")
    else:
        print("No valid background paths found.")
        
        
        
def generate_background_path_strength_cellwise_with_lexp(
    l_r_tf_tg_df: pd.DataFrame,
    combined_npz_path: str,
    global_row_names_path: str,
    global_col_names_path: str,
    ccc_lrp_path: str,
    base_path: str,
    output_dir: str = None,
    output_file: str = "background_cellwise_cascade_results.csv",
    random_seed: int = 42
) -> None:

    os.makedirs(output_dir, exist_ok=True)
    
    print("Loading data...")
    try:
        original_sparse = load_npz(combined_npz_path).tocsc()
        with open(global_row_names_path, 'r') as f:
            cell_names = json.load(f)
        with open(global_col_names_path, 'r') as f:
            r_tf_tg_pairs = json.load(f)
        ccc_lrp_df = pd.read_csv(ccc_lrp_path, sep='\t', index_col=0)
        
    except Exception as e:
        print(f"Error loading data: {e}")
        return
    print("Data loaded successfully")
    
    final_cell_names = cell_names * 10
    print("Final cell names length:", len(final_cell_names))

    expression_matrix = generate_neighbor_ligand_expression_matrix(
        base_path=base_path,
        cell_names=cell_names,
        repeat_times=10
    )

    print("Generating background data by row permutation...")
    np.random.seed(random_seed) 
    nonzero_rows = np.unique(original_sparse.nonzero()[0])
    background_matrices = []

    for _ in range(10):
        new_nonzero_rows = np.random.choice(np.arange(original_sparse.shape[0]), size=len(nonzero_rows), replace=False)
        
        permuted_indices = np.arange(original_sparse.shape[0])
        permuted_indices[nonzero_rows] = new_nonzero_rows
        
        background_sparse = csc_matrix(
            (original_sparse.data, 
            permuted_indices[original_sparse.indices], 
            original_sparse.indptr),
            shape=original_sparse.shape
        )
        
        background_matrices.append(background_sparse)

    final_background_sparse = vstack(background_matrices)

    print("Final background sparse matrix shape:", final_background_sparse.shape)

    r_tf_tg_to_col = {pair: idx for idx, pair in enumerate(r_tf_tg_pairs)}

    print("Identifying zero L-R pairs...")
    zero_lr_pairs = set()
    for col in ccc_lrp_df.columns:
        if np.all(ccc_lrp_df[col] == 0):
            zero_lr_pairs.add(col)
    print(f"Found {len(zero_lr_pairs)} zero L-R pairs to skip")

    print("Processing all ligand-receptor-TF-TG paths on randomized background...")
    result_data = {}
        
    for _, row in tqdm(l_r_tf_tg_df.iterrows(), total=len(l_r_tf_tg_df), desc="Calculating background paths"):
        ligand = row['Ligand_Symbol']
        receptor = row['Receptor_Symbol']
        tf = row['TF_Symbol']
        tg = row['TG_Symbol']
        l_r_pair = f"{ligand}->{receptor}"
        r_tf_tg_pair = f"{receptor}->{tf}->{tg}"
        path = f"{ligand}->{receptor}->{tf}->{tg}"
        
        if l_r_pair in zero_lr_pairs:
            continue
            
        if l_r_pair not in ccc_lrp_df.columns:
            continue
            
        if r_tf_tg_pair not in r_tf_tg_to_col:
            continue
        
        if ligand not in expression_matrix.index:
            if '_' in ligand:
                ligand_components = ligand.split('_')
                available_components = [comp for comp in ligand_components if comp in expression_matrix.index]
                if not available_components:
                    print(f"Warning: Ligand {ligand} not found in expression matrix")
                    continue
                ligand_expression = expression_matrix.loc[available_components].mean(axis=0).values
                # print(f"Using average expression for ligand components: {ligand_components}")
            else:
                print(f"Warning: Ligand {ligand} not found in expression matrix")
                continue
        else:
            ligand_expression = expression_matrix.loc[ligand].values   


            
        col_idx = r_tf_tg_to_col[r_tf_tg_pair]
        
        inter_signal = ccc_lrp_df[l_r_pair].values  
        intra_signal = final_background_sparse[:, col_idx].toarray().flatten()  
        
        total_signal = inter_signal * intra_signal * ligand_expression
        result_data[path] = total_signal
    
    if result_data:
        result_df = pd.DataFrame(result_data, index=final_cell_names)
        output_path = os.path.join(output_dir+output_file)
        result_df.to_csv(output_path, index=True)
        print(f"Unified background result saved to: {output_path}")
    else:
        print("No valid background paths found.")   
        
        


def Identify_volatile_paths_celltype(data, threshold=None, method='mad'):
    volatility_df = pd.DataFrame(
        index=data.index,
        columns=data.columns,
        dtype=float
    )
    outlier_report = {}

    for path in data.columns:
        values = data[path].values

        if method == 'median':
            median = np.median(values)
            adjusted_median = median if median != 0 else 1e-10
            scores = np.abs(values - median) / adjusted_median
            # scores = np.abs(values - np.median(values)) / np.median(values)
            volatility_df[path] = scores
            path_threshold = 0.3 if threshold is None else threshold
        elif method == 'mad':
            scores = mad_based_score(values)
            volatility_df[path] = scores
            path_threshold = 2.5 if threshold is None else threshold
        elif method == 'mean':
            mean = np.mean(values)
            adjusted_mean = mean if mean != 0 else 1e-10
            scores = np.abs(values - mean) / adjusted_mean
            volatility_df[path] = scores
            path_threshold = 0.3 if threshold is None else threshold
        elif method == 'ratio':
            total = sum(values)
            if total == 0:
                scores = [0] * len(values)
            else:
                scores = [x/total for x in values]
            volatility_df[path] = scores
            path_threshold = 0.3 if threshold is None else threshold
        else:
            raise ValueError("method must be 'median' or 'mad' or 'mean" or "ratio")

        outliers = volatility_df[path][volatility_df[path] > path_threshold]
        if not outliers.empty:
            outlier_report[path] = list(zip(outliers.index, outliers.values))
            
    volatility_bin = (volatility_df > path_threshold).astype(int)
    
    rows, cols = np.where(volatility_bin == 1)

    celltype_lst = volatility_bin.index[rows].tolist()
    lr_symbol_lst = volatility_bin.columns[cols].tolist()
    inter_score_lst = data.values[rows, cols].tolist()

    result_df = pd.DataFrame({
        'Path_Symbol': lr_symbol_lst,
        'Cell_Type': celltype_lst,
        'Comm_Score': inter_score_lst,
        'Z_Score': 2  
    })
    result_df = result_df.reset_index(drop=True)

    return result_df, volatility_df, volatility_bin, outlier_report



def Identify_concat_paths_celltype(sig_LR_pair_celltype,vola_LR_pair_celltype,out_path):
    merged = pd.merge(vola_LR_pair_celltype, 
                 sig_LR_pair_celltype[['Path_Symbol', 'Cell_Type']],
                 on=['Path_Symbol', 'Cell_Type'],
                 how='left',
                 indicator=True)

    to_add = merged[merged['_merge'] == 'left_only'].drop(columns='_merge')
    sig_LR_pair_celltype_updated = pd.concat([sig_LR_pair_celltype, to_add], ignore_index=True)
    sig_LR_pair_celltype_updated = sig_LR_pair_celltype_updated.sort_values(['Path_Symbol', 'Cell_Type'])
    sig_LR_pair_celltype_updated = sig_LR_pair_celltype_updated.reset_index(drop=True)
    
    sig_LR_pair_celltype_updated.to_csv(out_path, sep=",", index=False)
    # print(f"sig_Path_pair_celltype_updated saved to {out_path}")
    return sig_LR_pair_celltype_updated


def sig_LR_with_source_target(sig_df,Nei_adj,rna_smooth,cell_type):

    to_lst = []
    path_lst = []
    comm_score_lst = []
    z_score_lst = []
    from_lst = []
    source_lst = []
    target_lst = []
    
    Nei_adj_type = Nei_adj.copy()     
    
    for idx, row in sig_df.iterrows():
        lr_symbol = row['LR_Symbol']
        lig, rec = lr_symbol.split('->')
        Nei_adj_cur = Nei_adj_type.copy()
        
        Nei_adj_cur.index = cell_type.index     
        Nei_adj_cur = pd.concat([cell_type, Nei_adj_cur], axis=1)
        to_cell = row['Sample_Name']
        if to_cell not in Nei_adj_cur.index:
            continue
        from_cell_lst = Nei_adj_cur.index[Nei_adj_cur.loc[to_cell][1:-1].to_list()].to_list()
        genes = lig.split("_")
        if any(gene not in rna_smooth.index for gene in genes):
            continue
        if len(genes) == 1:
            sender_expression = rna_smooth.loc[lig].reindex(from_cell_lst)
        else:
            subunit_expression = rna_smooth.reindex(index=genes, columns=from_cell_lst)
            sender_expression = subunit_expression.mean(axis=0)
        from_cell_lst = sender_expression[sender_expression.gt(0)].index.dropna()
        for from_cell in from_cell_lst:
            to_lst.append(to_cell)
            path_lst.append(row['LR_Symbol'])
            comm_score_lst.append(row['Inter_Score'])
            z_score_lst.append(row['Z_Score'])
            from_lst.append(from_cell)
            source_lst.append(Nei_adj_cur.loc[from_cell]['cell_type'])
            target_lst.append(Nei_adj_cur.loc[to_cell]['cell_type'])

    results_df = pd.DataFrame({
        'from_cell': from_lst,
        'to_cell': to_lst,
        'source': source_lst,
        'target': target_lst,
        'lr_symbol': path_lst,
        'comm_score': comm_score_lst,
        'z_score': z_score_lst
    })

    return results_df
    
    
def sig_LR_with_source_target_celltypes(sif_df, agg_method='mean', min_cells_count=10):
    if not isinstance(sif_df, pd.DataFrame):
        raise ValueError("input needs to be pandas DataFrame")
    
    required_cols = ['lr_symbol', 'source', 'target', 'comm_score', 'z_score']
    missing = set(required_cols) - set(sif_df.columns)
    if missing:
        raise ValueError(f"sif_df is missing required columns: {missing}")
    
    group_cols = ['lr_symbol', 'source', 'target']
    count_df = sif_df.groupby(group_cols).size().reset_index(name='cells_count')
    valid_groups = count_df[count_df['cells_count'] >= min_cells_count]
    
    sig_df_filtered = sif_df.merge(
        valid_groups[group_cols],
        on=group_cols,
        how='inner'
    )
    
    result_df = (sig_df_filtered.groupby(group_cols).agg({
        'comm_score': agg_method,
        'z_score': agg_method
    }).reset_index())
    
    result_df = result_df.rename(columns={'lr_symbol': 'LR_Symbol',
                                          'source': 'Source_Type',
                                          'target': 'Target_Type',
                                          'comm_score': 'Comm_Score',
                                          'z_score': 'Z_Score'})

    return result_df



def get_significant_pairs(
    mc_adata,
    background_inter_df,
    celltype_key="cell_type",
    alpha=0.05,
    z_critical=None,
    agg_method="mean",
    volatile_threshold=2.5,
    volatile_method="mad",
    min_cells_count=10,
):
    """
    Identify significant LR pairs using background CCC scores.

    Results are stored in:
    - mc_adata.uns["CCC"]["sig_LRs_received"]
    - mc_adata.uns["CCC"]["sig_LRs_ct_received"]
    - mc_adata.uns["CCC"]["sig_LRs_res"]
    - mc_adata.uns["CCC"]["sig_LRs_res_ct"]
    """

    print('================================================================')
    print('Performing significant LR pairs identification ...')
    print('================================================================')

    if "CCC" not in mc_adata.uns:
        raise KeyError("mc_adata.uns['CCC'] does not exist.")

    if "LRI_module_strength" not in mc_adata.uns["CCC"]:
        raise KeyError("mc_adata.uns['CCC']['LRI_module_strength'] does not exist.")

    if celltype_key not in mc_adata.obs.columns:
        raise KeyError(f"{celltype_key} not found in mc_adata.obs.")

    sample_inter_df = mc_adata.uns["CCC"]["LRI_module_strength"].copy()

    cell_clus = mc_adata.obs[[celltype_key]].copy()
    cell_clus = cell_clus.rename(columns={celltype_key: "cell_type"})

    lr_lst = sample_inter_df.columns.tolist()
    common_lr = [lr for lr in lr_lst if lr in background_inter_df.columns]

    if len(common_lr) == 0:
        raise ValueError("No common LR columns between background_inter_df and sample_inter_df.")

    sub_background_inter_df = background_inter_df.loc[:, common_lr].copy()
    sample_inter_df = sample_inter_df.loc[:, common_lr].copy()

    if "smooth_exp" in mc_adata.uns["CCC"]:
        smooth_exp = mc_adata.uns["CCC"]["smooth_exp"]
    if "Nei_adj" in mc_adata.uns["CCC"]:
        Nei_adj = mc_adata.uns["CCC"]["Nei_adj"]

    # 1. Significant LR pairs, cell level.
    sig_LR_pair = Identify_significant_lr_pairs(
        background_inter_df=sub_background_inter_df,
        sample_inter_df=sample_inter_df,
        z_critical=z_critical,
        alpha=alpha,
    )

    # 2. Significant LR pairs, cell type level.
    sig_LR_pair_celltype = Identify_significant_lr_pairs_celltype(
        sig_LR_pair,
        cell_clus,
        agg_method=agg_method,
    )

    # 3. Volatile LR pairs across cell types.
    merged = sample_inter_df.join(cell_clus)
    sample_inter_ct_df = merged.groupby("cell_type").mean(numeric_only=True)
    sample_inter_ct_df.index.name = None

    (
        vola_LR_pair_celltype,
        vola_LR_pair_celltype_vscore,
        vola_LR_pair_celltype_bin,
        vola_LR_pair_celltype_report,
    ) = Identify_volatile_lr_pairs_celltype(
        sample_inter_ct_df,
        threshold=volatile_threshold,
        method=volatile_method,
    )

    # 4. Concatenate significant + volatile LR pairs.
    sig_LR_pair_celltype_concat = Identify_concat_lr_pairs_celltype(
        sig_LR_pair_celltype,
        vola_LR_pair_celltype
    )

    # 5. Source-target LR result.
    sig_LR_res = sig_LR_with_source_target(
        sig_LR_pair,
        Nei_adj,
        smooth_exp,
        cell_clus
    )

    # 6. Source-target cell type summary.
    sig_LR_res_ct = sig_LR_with_source_target_celltypes(
        sig_LR_res,
        agg_method=agg_method,
        min_cells_count=min_cells_count,
    )

    mc_adata.uns["CCC"]["sig_LRs_received"] = sig_LR_pair
    mc_adata.uns["CCC"]["sig_LRs_ct_received"] = sig_LR_pair_celltype_concat
    mc_adata.uns["CCC"]["sig_LRs_res"] = sig_LR_res
    mc_adata.uns["CCC"]["sig_LRs_res_ct"] = sig_LR_res_ct

    return mc_adata




def sig_path_with_source_target(base_path, db, gene_role, cell_type, Nei_adj, rna_smooth=None):
    if gene_role not in ['Ligand_Symbol', 'TG_Symbol']:
        raise ValueError("gene_role must be either 'Ligand_Symbol' or 'TG_Symbol'")
    elif gene_role == 'Ligand_Symbol':
        gene_lst = db['Ligand_Symbol'].dropna().unique()
        stats_dir = base_path + 'CCC/Stats_results_Lig/'
    else:
        gene_lst = db['TG_Symbol'].dropna().unique()
        stats_dir = base_path + 'CCC/Stats_results_TG/'

    to_lst = []
    path_lst = []
    comm_score_lst = []
    z_score_lst = []
    from_lst = []
    source_lst = []
    target_lst = []
        
    cell_type.rename(columns={'celltype': 'cell_type'}, inplace=True)     
    
    Nei_adj_type = Nei_adj.copy()
    Nei_adj_type.index = cell_type.index
    Nei_adj_type = pd.concat([cell_type, Nei_adj_type], axis=1)
    
    for gene in tqdm(gene_lst, desc=f"Processing {gene_role}s"):
        sig_path_file = stats_dir + 'Significant_paths_' + str(gene) + '.csv'
        if not os.path.exists(sig_path_file):
            print(f"Warning: File not found - {sig_path_file}")
            continue
        sig_df = pd.read_csv(sig_path_file, index_col=None)
        for idx, row in sig_df.iterrows():
            to_cell = row['Sample_Name']
            from_cell_lst = Nei_adj_type.index[Nei_adj_type.loc[to_cell][1:-1].to_list()].to_list()
            if rna_smooth is not None:
                ligand = row["Path_Symbol"].split("->", 1)[0]
                genes = ligand.split("_")

                if any(gene not in rna_smooth.index for gene in genes):
                    continue

                if len(genes) == 1:
                    sender_expression = rna_smooth.loc[ligand].reindex(from_cell_lst)
                else:
                    subunit_expression = rna_smooth.reindex(
                        index=genes, columns=from_cell_lst
                    )
                    sender_expression = subunit_expression.mean(axis=0)

                from_cell_lst = sender_expression[sender_expression.gt(0)].index
            for from_cell in from_cell_lst:
                to_lst.append(to_cell)
                path_lst.append(row['Path_Symbol'])
                comm_score_lst.append(row['Comm_Score'])
                z_score_lst.append(row['Z_Score'])
                from_lst.append(from_cell)
                source_lst.append(Nei_adj_type.loc[from_cell]['cell_type'])
                target_lst.append(Nei_adj_type.loc[to_cell]['cell_type'])
    results_df = pd.DataFrame({
        'from_cell': from_lst,
        'to_cell': to_lst,
        'source': source_lst,
        'target': target_lst,
        'path_symbol': path_lst,
        'comm_score': comm_score_lst,
        'z_score': z_score_lst
    })

    return results_df



def sig_path_with_source_target_celltypes(base_path, sif_df, agg_method='mean', min_cells_count=10):
    if not isinstance(sif_df, pd.DataFrame):
        raise ValueError("input needs to be pandas DataFrame")
    
    required_cols = ['path_symbol', 'source', 'target', 'comm_score', 'z_score']
    missing = set(required_cols) - set(sif_df.columns)
    if missing:
        raise ValueError(f"sif_df is missing required columns: {missing}")
    
    group_cols = ['path_symbol', 'source', 'target']
    count_df = sif_df.groupby(group_cols).size().reset_index(name='cells_count')
    valid_groups = count_df[count_df['cells_count'] >= min_cells_count]
    
    sig_df_filtered = sif_df.merge(
        valid_groups[group_cols],
        on=group_cols,
        how='inner'
    )
    
    result_df = (sig_df_filtered.groupby(group_cols).agg({
        'comm_score': agg_method,
        'z_score': agg_method
    }).reset_index())
    
    result_df = result_df.rename(columns={'path_symbol': 'LR_Symbol',
                                          'source': 'Source_Type',
                                          'target': 'Target_Type',
                                          'comm_score': 'Comm_Score',
                                          'z_score': 'Z_Score'})

    return result_df


def get_significant_paths(
    mc_adata,
    base_path,
    focus_L_R_TF_TG_df=None,
    L_R_TF_TG_df=None,
    background_inter_df=None,
    celltype_key="cell_type",
    ligand_wise=True,
    tg_wise=True,
    run_background=True,
    run_source_target=True,
    use_parallel=False,
    threads=8,
    background_number=10,
    gene_role_for_source_target="Ligand_Symbol",
    z_critical=None,
    alpha=0.05,
    volatile_threshold=0.1,
    volatile_method="ratio",
    agg_method="mean",
    min_cells_count=10,
):
    """
    Identify significant L-R-TF-TG paths using background path strength.

    Stores:
    - mc_adata.uns["CCC"]["sig_paths_ligand"]
    - mc_adata.uns["CCC"]["sig_paths_ligand_ct"]
    - mc_adata.uns["CCC"]["sig_paths_tg"]
    - mc_adata.uns["CCC"]["sig_paths_tg_ct"]
    - mc_adata.uns["CCC"]["sig_paths_res"]
    - mc_adata.uns["CCC"]["sig_paths_res_ct"]
    """
    print('================================================================')     
    print('Performing significant L-R-TF-TG paths identification ...')     
    print('================================================================')

    if not base_path.endswith("/"):
        base_path += "/"

    if "CCC" not in mc_adata.uns:
        raise KeyError("mc_adata.uns['CCC'] does not exist.")

    if celltype_key not in mc_adata.obs.columns:
        raise KeyError(f"{celltype_key} not found in mc_adata.obs.")

    if L_R_TF_TG_df is None:
        if "L-R-TF-TG_db" in mc_adata.uns["CCC"]:
            L_R_TF_TG_df = mc_adata.uns["CCC"]["L-R-TF-TG_db"]
        else:
            raise KeyError(
                "Please provide L_R_TF_TG_df or store it in "
                "mc_adata.uns['CCC']['L_R_TF_TG_df']."
            )

    if focus_L_R_TF_TG_df is None:     
        focus_L_R_TF_TG_df = L_R_TF_TG_df

    cell_clus = mc_adata.obs[[celltype_key]].copy()
    cell_clus = cell_clus.rename(columns={celltype_key: "cell_type"})

    ccc_dir = base_path + "CCC/"
    bg_dir = base_path + "Bg_CCC/"
    lrtftg_dir = ccc_dir + "L_R_TF_TG/"

    os.makedirs(ccc_dir, exist_ok=True)
    os.makedirs(bg_dir, exist_ok=True)
    os.makedirs(lrtftg_dir, exist_ok=True)

    if "Nei_adj" not in mc_adata.uns["CCC"]:
        raise KeyError("mc_adata.uns['CCC']['Nei_adj'] does not exist.")
    else:
        Nei_adj = mc_adata.uns["CCC"]["Nei_adj"]

    # Prepare background LR matrix.
    if background_inter_df is None:
        bg_concat_path = bg_dir + "LRI_module_strength_concat.txt"

        if not os.path.exists(bg_concat_path):
            raise FileNotFoundError(
                "background_inter_df is None and "
                f"{bg_concat_path} does not exist."
            )

        background_inter_df = pd.read_csv(
            bg_concat_path,
            sep="\t",
            index_col=0,
        )

    InterCCC_random_pidx = background_inter_df.copy()

    for _ in tqdm(range(background_number), desc="Permuting InterCCC"):
        InterCCC_random_pidx = InterCCC_random_pidx.iloc[
            np.random.permutation(len(background_inter_df))
        ]

    InterCCC_random_pidx.index = background_inter_df.index

    random_lri_path = bg_dir + "LRI_module_strength_concat_random_pidx.txt"

    if run_background:
        if ligand_wise:
            if use_parallel:
                generate_background_path_strength_parallel(
                    l_r_tf_tg_df=L_R_TF_TG_df,
                    combined_npz_path=ccc_dir + "R_TF_TG/combined_results.npz",
                    global_row_names_path=ccc_dir + "R_TF_TG/combined_row_names.json",
                    global_col_names_path=ccc_dir + "R_TF_TG/combined_col_names.json",
                    ccc_lrp_df=InterCCC_random_pidx,
                    output_dir=lrtftg_dir + "random_ligand_cascade_results",
                    n_processes=threads,
                    background_number=background_number,
                )
            else:
                generate_background_path_strength(
                    l_r_tf_tg_df=L_R_TF_TG_df,
                    combined_npz_path=ccc_dir + "R_TF_TG/combined_results.npz",
                    global_row_names_path=ccc_dir + "R_TF_TG/combined_row_names.json",
                    global_col_names_path=ccc_dir + "R_TF_TG/combined_col_names.json",
                    ccc_lrp_df=InterCCC_random_pidx,
                    output_dir=lrtftg_dir + "random_ligand_cascade_results",
                    background_number=background_number,
                )

        if tg_wise:
            if use_parallel:
                generate_background_path_strength_by_tg_parallel(
                    l_r_tf_tg_df=L_R_TF_TG_df,
                    combined_npz_path=ccc_dir + "R_TF_TG/combined_results.npz",
                    global_row_names_path=ccc_dir + "R_TF_TG/combined_row_names.json",
                    global_col_names_path=ccc_dir + "R_TF_TG/combined_col_names.json",
                    ccc_lrp_df=InterCCC_random_pidx,
                    output_dir=lrtftg_dir + "random_TG_cascade_results",
                    n_processes=threads,
                    background_number=background_number,
                )
            else:
                generate_background_path_strength_by_tg(
                    l_r_tf_tg_df=L_R_TF_TG_df,
                    combined_npz_path=ccc_dir + "R_TF_TG/combined_results.npz",
                    global_row_names_path=ccc_dir + "R_TF_TG/combined_row_names.json",
                    global_col_names_path=ccc_dir + "R_TF_TG/combined_col_names.json",
                    ccc_lrp_df=InterCCC_random_pidx,
                    output_dir=lrtftg_dir + "random_TG_cascade_results",
                    background_number=background_number,
                )

    if ligand_wise:
        ligand_background_dir = lrtftg_dir + "random_ligand_cascade_results/"
        
        sig_path_dict_lig = Identify_significant_paths_by_gene_role(
            base_path=base_path,
            L_R_TF_TG_df=focus_L_R_TF_TG_df,
            gene_role="Ligand_Symbol",
            background_dir=ligand_background_dir,
            sample_dir=lrtftg_dir + "ligand_cascade_results/",
            output_dir=ccc_dir + "Stats_results_Lig/",
            z_critical=z_critical,
            alpha=alpha,
        )

        sig_path_ct_dict_lig = Identify_significant_paths_celltype_by_gene_role(
            base_path=base_path,
            L_R_TF_TG_df=focus_L_R_TF_TG_df,
            celltype_df=cell_clus,
            gene_role="Ligand_Symbol",
            stats_dir=ccc_dir + "Stats_results_Lig/",
            sample_dir=lrtftg_dir + "ligand_cascade_results/",
            output_dir=ccc_dir + "Stats_results_Lig/",
            volatile_threshold=volatile_threshold,
            volatile_method=volatile_method,
            agg_method=agg_method,
        )

        mc_adata.uns["CCC"]["sig_paths_ligand-wise"] = sig_path_dict_lig
        mc_adata.uns["CCC"]["sig_paths_ligand-wise_ct"] = sig_path_ct_dict_lig

    if tg_wise:
        tg_background_dir = lrtftg_dir + "random_TG_cascade_results/"

        sig_path_dict_tg = Identify_significant_paths_by_gene_role(
            base_path=base_path,
            L_R_TF_TG_df=focus_L_R_TF_TG_df,
            gene_role="TG_Symbol",
            background_dir=tg_background_dir,
            sample_dir=lrtftg_dir + "TG_cascade_results/",
            output_dir=ccc_dir + "Stats_results_TG/",
            z_critical=z_critical,
            alpha=alpha,
        )

        sig_path_ct_dict_tg = Identify_significant_paths_celltype_by_gene_role(
            base_path=base_path,
            L_R_TF_TG_df=focus_L_R_TF_TG_df,
            celltype_df=cell_clus,
            gene_role="TG_Symbol",
            stats_dir=ccc_dir + "Stats_results_TG/",
            sample_dir=lrtftg_dir + "TG_cascade_results/",
            output_dir=ccc_dir + "Stats_results_TG/",
            volatile_threshold=volatile_threshold,
            volatile_method=volatile_method,
            agg_method=agg_method,
        )

        mc_adata.uns["CCC"]["sig_paths_tg-wise"] = sig_path_dict_tg
        mc_adata.uns["CCC"]["sig_paths_tg-wise_ct"] = sig_path_ct_dict_tg

    if run_source_target:
        if gene_role_for_source_target not in ["Ligand_Symbol", "TG_Symbol"]:
            raise ValueError("gene_role_for_source_target must be 'Ligand_Symbol' or 'TG_Symbol'.")

        sig_path_res = sig_path_with_source_target(
            base_path,
            focus_L_R_TF_TG_df,
            gene_role_for_source_target,
            cell_clus,
            Nei_adj,
            rna_smooth=mc_adata.uns["CCC"]["smooth_exp"],
        )

        sig_path_res_ct = sig_path_with_source_target_celltypes(
            base_path,
            sig_path_res,
            agg_method=agg_method,
            min_cells_count=min_cells_count,
        )

        mc_adata.uns["CCC"]["sig_paths_res"] = sig_path_res
        mc_adata.uns["CCC"]["sig_paths_res_ct"] = sig_path_res_ct

    return mc_adata



def calculate_all_tf_tg_scores_ablation(rna_mat, tf_list, tg_list):
    """
    Calculate TF-TG score after ablation of ATAC information (dependent only on RNA expression level)
    """
    
    samples = rna_mat.columns
    
    tfs = list(set(tf_list))
    tgs = list(set(tg_list))
    
    tf_tg_columns = [f"{tf}->{tg}" for tf in tfs for tg in tgs]
    
    final_results = pd.DataFrame(
        index=samples,
        columns=tf_tg_columns,
        dtype=float
    )
    
    for sample in tqdm(samples, desc="Processing cells (Ablation Mode)"):
        
        sample_rna = rna_mat[sample]
        
        tf_vals = sample_rna.reindex(tfs, fill_value=0.0).values
        tg_vals = sample_rna.reindex(tgs, fill_value=0.0).values
        
        score_matrix = np.outer(tf_vals, tg_vals)
        
        final_results.loc[sample] = score_matrix.ravel()
    
    return final_results


def run_intra_strength_ablation_pipeline(
    base_path,
    rna_mat_minmax,
    gene_rep,
    tf_rep,
    cell_rep,
    L_R_TF_TG_df
):
    """
    Run ablation intracellular R-TF-TG strength pipeline.

    In this ablation mode:
    1. TF-TG scores are calculated using RNA expression only.
    2. Receptor-TF PCC scores are set to 1.0.
    3. Intermediate TF-TG, R_TF_TG_Reg, and R_TF_TG_Cor files are not saved.
    4. Only final R-TF-TG results are saved to:
        base_path + 'CCC/R_TF_TG/'
    """

    print("Step 1/5: Calculating ablation TF-TG scores using RNA expression only...")

    tf_tg_scores = calculate_all_tf_tg_scores_ablation(
        rna_mat=rna_mat_minmax,
        tf_list=list(set(L_R_TF_TG_df['TF_Symbol'].to_list())),
        tg_list=list(set(L_R_TF_TG_df['TG_Symbol'].to_list()))
    )

    print(f"Ablation TF-TG scores calculated. Shape: {tf_tg_scores.shape}")

    print("Step 2/5: Filtering non-zero ablation TF-TG scores...")
    tf_tg_scores_df = tf_tg_scores.loc[:, (tf_tg_scores != 0).any()]
    print(f"Non-zero ablation TF-TG score matrix shape: {tf_tg_scores_df.shape}")

    print("Step 3/5: Preparing Receptor-TF scores for ablation mode...")

    rec_tf_df = L_R_TF_TG_df[
        ['Receptor_Symbol', 'TF_Symbol']
    ].drop_duplicates().reset_index(drop=True)

    rec_tf_pcc = rec_tf_df.copy()

    rec_tf_pcc['scores'] = 1.0

    print(f"Ablation Receptor-TF score matrix prepared. Shape: {rec_tf_pcc.shape}")

    print("Step 4/5: Calculating ablation R-TF-TG regulation scores...")

    (
        cell_results_reg,
        combined_results_reg,
        global_row_names,
        global_col_names,
        global_cell_names
    ) = calculate_r_tf_tg_reg(
        cell_rep=cell_rep,
        tf_tg_score_df=tf_tg_scores_df,
        rec_tf_pcc=rec_tf_pcc,
        rna_mat=rna_mat_minmax
    )

    print("Ablation R-TF-TG regulation scores calculated.")
    print(f"Number of receptors: {len(global_row_names)}")
    print(f"Number of TF-TG pairs: {len(global_col_names)}")

    print("Step 5/5: Calculating ablation R-TF-TG correlation scores...")

    cell_results_cor, combined_cor = calculate_r_tf_tg_cor(
        gene_rep=gene_rep,
        tf_rep=tf_rep,
        cell_rep=cell_rep,
        receptors=global_row_names,
        tf_tg_pairs=global_col_names,
        reg_cell_results=cell_results_reg
    )

    print("Ablation R-TF-TG correlation scores calculated.")

    print("Combining ablation regulation and correlation scores into final R-TF-TG strength...")

    final_output_dir = base_path + "CCC/R_TF_TG"

    # [MODIFIED] use in-memory cor/reg results; only final R_TF_TG folder is saved
    cell_results_tol, combined_tol = calculate_r_tf_tg_strength(
        cell_rep=cell_rep,
        cor_cell_results=cell_results_cor,
        reg_cell_results=cell_results_reg,
        receptors=global_row_names,
        tf_tg_pairs=global_col_names,
        output_dir=final_output_dir
    )

    print("Ablation R-TF-TG strength calculation completed.")
    print(f"Final ablation R-TF-TG results saved to: {final_output_dir}")

    return {
        "tf_tg_scores": tf_tg_scores,
        "tf_tg_scores_df": tf_tg_scores_df,
        "rec_tf_pcc": rec_tf_pcc,
        "cell_results_reg": cell_results_reg,
        "combined_results_reg": combined_results_reg,
        "cell_results_cor": cell_results_cor,
        "combined_cor": combined_cor,
        "cell_results_tol": cell_results_tol,
        "combined_tol": combined_tol,
        "global_row_names": global_row_names,
        "global_col_names": global_col_names,
        "global_cell_names": global_cell_names,
    }
