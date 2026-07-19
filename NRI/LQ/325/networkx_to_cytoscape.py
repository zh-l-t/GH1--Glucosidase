import networkx as nx
import numpy as np
import pandas as pd
import os
import argparse

parser = argparse.ArgumentParser('Generate GPCR GraphML for Cytoscape.')
parser.add_argument('--num-residues', type=int, default=303, help='Number of residues.')
parser.add_argument('--filename', type=str, default='logs/out_probs_train.npy', help='Input probs file.')
parser.add_argument('--threshold', type=float, default=0.1, help='Edge weight threshold.')
parser.add_argument('--output-prefix', type=str, default='gpcr_agonist', help='Prefix for output files.')
args = parser.parse_args()

def lighten_color(hex_color, factor=0.5):
    hex_color = hex_color.lstrip('#')
    rgb = tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
    light_rgb = tuple(int(c + (255 - c) * factor) for c in rgb)
    return '#{:02X}{:02X}{:02X}'.format(*light_rgb)

GPCR_DOMAINS = {
    "βα1": (11, 71),  "βα2": (72, 111),  "βα3": (114, 154),
    "βα4": (160, 211),  "βα5": (216, 255), "βα6": (291, 342),
    "βα7": (347, 388), "βα8": (394, 441) 
}

gpcr_nodes = list(GPCR_DOMAINS.keys())
node_colors = [
    '#B3DE69', '#8DD3C7', '#FFFFB3', '#BEBADA', '#FB8072',
    '#80B1D3', '#FDB462', '#FCCDE5'
]
color_dict = dict(zip(gpcr_nodes, node_colors))

def get_domain_matrix():
    print(f"Loading predictions from {args.filename}...")
    a = np.load(args.filename)
    probs = a[:, :, 1] + a[:, :, 2] + a[:, :, 3]
    results = np.mean(probs, axis=0)

    edges_results = np.zeros((args.num_residues, args.num_residues))
    count = 0
    for i in range(args.num_residues):
        for j in range(args.num_residues):
            if i != j:
                edges_results[i, j] = results[count]
                count += 1

    print("Calculating domain-level interactions...")
    num_domains = len(gpcr_nodes)
    domain_matrix = np.zeros((num_domains, num_domains))
    
    for i, name_i in enumerate(gpcr_nodes):
        start_i, end_i = GPCR_DOMAINS[name_i]
        len_i = end_i - start_i
        if len_i <= 0: continue 
        
        for j, name_j in enumerate(gpcr_nodes):
            start_j, end_j = GPCR_DOMAINS[name_j]
            len_j = end_j - start_j
            if len_j <= 0: continue
            
            if i == j:
                domain_matrix[i, j] = 0
            else:
                sub_matrix = edges_results[start_i:end_i, start_j:end_j]
                domain_matrix[i, j] = np.sum(sub_matrix) / (len_i * len_j)
                
    return domain_matrix.T  

def generate_gpcr_graphml(total_matrix):
    print("Building NetworkX graphs...")
    
    G_total = nx.DiGraph()
    G_forward = nx.DiGraph() 
    G_backward = nx.DiGraph()
    
    for G in [G_total, G_forward, G_backward]:
        G.add_nodes_from(gpcr_nodes)
        for node in G.nodes():
            G.nodes[node]['fill_color'] = color_dict[node]

    for i in range(len(gpcr_nodes)):
        for j in range(len(gpcr_nodes)):
            weight = total_matrix[i][j]
            if weight >= args.threshold:
                source = gpcr_nodes[i]
                target = gpcr_nodes[j]
                
                source_color = color_dict[source]
                light_edge_color = lighten_color(source_color, factor=0.5) 
                
                G_total.add_edge(source, target, weight=float(weight), edge_color=light_edge_color)
                
                if i < j:
                    G_forward.add_edge(source, target, weight=float(weight), edge_color=light_edge_color)
                elif i > j:
                    G_backward.add_edge(source, target, weight=float(weight), edge_color=light_edge_color)

    # === 修复点：在保存文件之前，为三个网络分别计算度数属性 ===
    for G in [G_total, G_forward, G_backward]:
        out_degrees = dict(G.out_degree(weight='weight'))
        in_degrees = dict(G.in_degree(weight='weight'))
        for node in G.nodes():
            G.nodes[node]['out_degree_weight'] = float(out_degrees[node])
            G.nodes[node]['in_degree_weight'] = float(in_degrees[node])
            G.nodes[node]['total_degree'] = float(out_degrees[node] + in_degrees[node])
    # ==========================================================

    os.makedirs('logs', exist_ok=True)
    
    file_total = f"logs/{args.output_prefix}_total_network.graphml"
    file_forward = f"logs/{args.output_prefix}_forward_network.graphml"
    file_backward = f"logs/{args.output_prefix}_backward_network.graphml"
    
    nx.write_graphml(G_total, file_total)
    nx.write_graphml(G_forward, file_forward)
    nx.write_graphml(G_backward, file_backward)
    
    print(f"✅ 成功导出总网络: {file_total}")
    print(f"✅ 成功导出正向网络: {file_forward}")
    print(f"✅ 成功导出逆向网络: {file_backward}")

if __name__ == "__main__":
    matrix = get_domain_matrix()
    generate_gpcr_graphml(matrix)
