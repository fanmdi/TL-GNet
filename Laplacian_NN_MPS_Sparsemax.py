import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
import numpy as np
import pickle
import matplotlib.pyplot as plt
from sklearn.model_selection import KFold
from scipy.stats import pearsonr
from scipy.spatial.distance import jensenshannon
import matplotlib.pyplot as plt
import networkx as nx
# from torch_sparsemax import Sparsemax

def add_graph_topology_features(df):
    # Create graph from OD data
    G = nx.DiGraph()
    for _, row in df.iterrows():
        # if row['chosen'] == 1:
            G.add_edge(row['ORIGSA1_2021'], row['DESTSA1_2021'])

    # Remove self-loops
    G.remove_edges_from(nx.selfloop_edges(G))

    # Now it's safe to compute topological metrics
    deg = dict(G.degree())
    closeness = nx.closeness_centrality(G)
    betweenness = nx.betweenness_centrality(G)
    pagerank = nx.pagerank(G)
    core = nx.core_number(G)  # ← this line will now work

    for col, metric in [
        ('origin_degree', deg),
        ('origin_closeness', closeness),
        ('origin_betweenness', betweenness),
        ('origin_pagerank', pagerank),
        ('origin_core', core)
    ]:
        df[col] = df['ORIGSA1_2021'].map(metric)

    for col, metric in [
        ('dest_degree', deg),
        ('dest_closeness', closeness),
        ('dest_betweenness', betweenness),
        ('dest_pagerank', pagerank),
        ('dest_core', core)
    ]:
        df[col] = df['DESTSA1_2021'].map(metric)

    return df

def compute_normalized_laplacian(adj_matrix):
    """
    Compute the symmetric normalized Laplacian L_sym = I - D^{-1/2} A D^{-1/2}
    """
    A = adj_matrix  # already a torch tensor on the correct device
    device = A.device

    D = torch.diag(A.sum(dim=1)).to(device)
    D_inv_sqrt = torch.diag(1.0 / torch.sqrt(D.diag() + 1e-9)).to(device)
    I = torch.eye(A.size(0), device=device)  # ✅ Now on same device

    L_sym = I - D_inv_sqrt @ A @ D_inv_sqrt
    return L_sym


def create_adj_matrix(df, destinations):
    """
    Two destinations are linked if they are both visited from the same origin.
    """
    n_dest = len(destinations)
    dest_to_idx = {d: i for i, d in enumerate(destinations)}
    adj_matrix = np.zeros((n_dest, n_dest), dtype=np.float32)

    grouped = df.groupby('ORIGSA1_2021')['DESTSA1_2021'].apply(list)
    for dest_list in grouped:
        for i in range(len(dest_list)):
            for j in range(i + 1, len(dest_list)):
                d1 = dest_to_idx[dest_list[i]]
                d2 = dest_to_idx[dest_list[j]]
                adj_matrix[d1, d2] = 1
                adj_matrix[d2, d1] = 1  # Symmetric

    return adj_matrix

def compute_feature_importance(model, X_tensor, y_tensor, device):
    model.eval()
    X_tensor = X_tensor.clone().detach().requires_grad_(True).to(device)
    y_tensor = y_tensor.to(device)

    with torch.enable_grad():
        # preds, _ = model(X_tensor)
        preds = model(X_tensor)
        loss = F.mse_loss(preds.view(-1, 1), y_tensor)
        loss.backward()

    importances = X_tensor.grad.abs().mean(dim=0).cpu().numpy()
    return importances


def Laplacian_nn(df, lampda_val, training_percentage, epoch, scaler_name, model_name, HD, LR, device):
    
    # Ensure unique origins are used for splitting
    unique_origins = df['ORIGSA1_2021'].unique()
    num_train_origins = int(training_percentage * len(unique_origins))

    origins_train = list(unique_origins[:num_train_origins])
    origins_test = list(unique_origins[num_train_origins:])

    df_train = df[df['ORIGSA1_2021'].isin(origins_train)].copy()
    df_test = df[df['ORIGSA1_2021'].isin(origins_test)].copy()

    features = ['Hop','Population_origin', 'Population_destination',  'stations', 
        'Number of Links/Number of Nodes', 'Intersection Count', 'Commercial',
        'Education',  'Industrial', 'Parkland',
        'Transport', 'Water',
        'stations_origin',
        'Number of Links/Number of Nodes_origin', 'Intersection Count_origin',
        'Commercial_origin', 'Education_origin', 
        'Industrial_origin', 'Parkland_origin',
        'Transport_origin',
        'Water_origin', 'Household median age', 'Weekly household income',
        'DISTANCE']     
    
    features += [
    'origin_degree', 'dest_degree',
    'origin_closeness', 'dest_closeness',
    'origin_betweenness', 'dest_betweenness',
    'origin_pagerank', 'dest_pagerank',
    'origin_core', 'dest_core']

    # Mapping
    origins = df['ORIGSA1_2021'].unique()
    destinations = df['DESTSA1_2021'].unique()
    origin_to_idx = {o: i for i, o in enumerate(origins)}
    destination_to_idx = {d: i for i, d in enumerate(destinations)}
    df_train['origin_idx'] = df_train['ORIGSA1_2021'].map(origin_to_idx)
    df_train['destination_idx'] = df_train['DESTSA1_2021'].map(destination_to_idx)
    df_test['origin_idx'] = df_test['ORIGSA1_2021'].map(origin_to_idx)
    df_test['destination_idx'] = df_test['DESTSA1_2021'].map(destination_to_idx)

    # Features and target
    X_train = df_train[features].replace([np.inf, -np.inf], np.nan).fillna(0).values
    y_train = df_train['Weighted_Trips_SA1'].values.reshape(-1, 1)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    # Save the scaler
    with open(scaler_name, 'wb') as f:
        pickle.dump(scaler, f)

    X_train_tensor = torch.tensor(X_train_scaled, dtype=torch.float32).to(device).to(device)
    y_train_tensor = torch.tensor(y_train, dtype=torch.float32).to(device).to(device)

    if len(df_test) > 0:
        X_test = df_test[features].replace([np.inf, -np.inf], np.nan).fillna(0).values
        y_test = df_test['Weighted_Trips_SA1'].values.reshape(-1, 1)
        X_test_scaled = scaler.transform(X_test)
        X_test_tensor = torch.tensor(X_test_scaled, dtype=torch.float32).to(device).to(device)
        y_test_tensor = torch.tensor(y_test, dtype=torch.float32).to(device).to(device)
        df_test['origin_local_idx'] = df_test['ORIGSA1_2021'].map({o: i for i, o in enumerate(origins_test)})
        has_test = True
    else:
        has_test = False

    # Model
    class FlowPredictor(nn.Module):
        def __init__(self, input_dim, hidden_dim):
            super().__init__()
            self.fc1 = nn.Linear(input_dim, hidden_dim)
            self.fc2 = nn.Linear(hidden_dim, 1)

        def forward(self, x):
            return self.fc2(F.relu(self.fc1(x))).squeeze()
        

    class Sparsemax(nn.Module):
        def __init__(self, dim=None):
            super().__init__()
            self.dim = dim

        def forward(self, input):
            # subtract max for numerical stability
            input = input - input.max(dim=self.dim, keepdim=True)[0]

            # sort input in descending order
            zs = torch.sort(input, descending=True, dim=self.dim)[0]

            # build r sequence (1..k)
            r_seq = torch.arange(1, zs.size(self.dim) + 1, device=input.device, dtype=input.dtype).view(
                [1 if i != self.dim else -1 for i in range(input.dim())]
            )

            # compute cumulative sums and threshold
            bound = 1 + r_seq * zs
            cumsum_zs = zs.cumsum(dim=self.dim)
            is_gt = (bound > cumsum_zs)
            k = is_gt.sum(dim=self.dim, keepdim=True)
            tau = (cumsum_zs.gather(self.dim, k - 1) - 1) / k

            # projection onto simplex
            output = torch.clamp(input - tau, min=0)
            return output

    model = FlowPredictor(input_dim=X_train_tensor.shape[1], hidden_dim=HD).to(device).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    df_train['O_i'] = df_train.groupby('origin_idx')['Weighted_Trips_SA1'].transform('sum')
    O_i_tensor_train = torch.tensor(df_train['O_i'].values, dtype=torch.float32).reshape(-1, 1).to(device).to(device)

    n_dest = len(destinations)

    adj_matrix_np = create_adj_matrix(df_train, destinations)
    adj_matrix = torch.tensor(adj_matrix_np, dtype=torch.float32).to(device)

    # adj_matrix = torch.eye(n_dest).to(device).to(device)

    # Training loop
    for ep in range(epoch):
        optimizer.zero_grad()
        scores = model(X_train_tensor)

        scores_by_origin = torch.zeros((len(origins_train), len(destinations)), device=device)
        for i, o in enumerate(origins_train):
            mask = df_train['ORIGSA1_2021'] == o
            idxs = np.where(mask.values)[0]
            scores_o = scores[idxs]
            dest_ids = torch.tensor(df_train.iloc[idxs]['destination_idx'].values).to(device).to(device)
            # probs_o = F.softmax(scores_o, dim=0)
            sparsemax = Sparsemax(dim=0)
            probs_o = sparsemax(scores_o)
            scores_by_origin[i].scatter_(0, dest_ids, probs_o)

        # origin_indices = df_train['origin_idx'].values
        local_origin_idx_map = {o: i for i, o in enumerate(origins_train)}
        df_train['origin_local_idx'] = df_train['ORIGSA1_2021'].map(local_origin_idx_map)
        origin_indices = df_train['origin_local_idx'].values

        dest_indices = df_train['destination_idx'].values
        pred_probs = scores_by_origin[origin_indices, dest_indices].reshape(-1, 1)
        pred_flows = pred_probs * O_i_tensor_train

        loss_ce = F.mse_loss(pred_flows, y_train_tensor)

        D = torch.diag(adj_matrix.sum(dim=1))
        L = D - adj_matrix

        # L = compute_normalized_laplacian(adj_matrix)

        loss_lap = torch.trace(scores_by_origin @ L @ scores_by_origin.T)
        loss = loss_ce + lampda_val * loss_lap
        # loss = loss_lap

        loss.backward()
        optimizer.step()
        if ep % 10 == 0:
            print(f"Epoch {ep} - Loss: {loss.item():.4f}")


    importances = compute_feature_importance(model, X_train_tensor, y_train_tensor, device)

    # Sort and plot
    sorted_idx = np.argsort(importances)[::-1]
    plt.figure(figsize=(12, 6))
    plt.bar([features[i] for i in sorted_idx], importances[sorted_idx])
    plt.xticks(rotation=90)
    plt.title("Feature Importance via Input Gradient Magnitude")
    plt.tight_layout()
    plt.show()


    # Save model
    torch.save(model.state_dict(), model_name)
    print(f"✅ Model saved to: {model_name}")
    print(f"✅ Scaler saved to: {scaler_name}")

    # Test evaluation (optional)
    if has_test:
        df_test['O_i'] = df_test.groupby('origin_idx')['Weighted_Trips_SA1'].transform('sum')
        O_i_tensor_test = torch.tensor(df_test['O_i'].values, dtype=torch.float32).reshape(-1, 1).to(device).to(device)

        with torch.no_grad():
            scores_test = model(X_test_tensor)
            scores_by_origin_test = torch.zeros((len(origins_test), len(destinations)), device=device)
            for i, o in enumerate(origins_test):
                mask = df_test['ORIGSA1_2021'] == o
                idxs = np.where(mask.values)[0]
                scores_o = scores_test[idxs]
                dest_ids = torch.tensor(df_test.iloc[idxs]['destination_idx'].values).to(device).to(device)
                probs_o = F.sparsemax(scores_o, dim=0)
                scores_by_origin_test[i].scatter_(0, dest_ids, probs_o)

            pred_probs_test = scores_by_origin_test[
                df_test['origin_local_idx'].values, df_test['destination_idx'].values
            ].reshape(-1, 1)
            pred_flows_test = pred_probs_test * O_i_tensor_test

            def compute_cpc(y_true, y_pred):
                min_flow = torch.min(y_true, y_pred)
                numerator = min_flow.sum()
                denominator = y_true.sum() + y_pred.sum()
                return (2 * numerator / (denominator + 1e-9)).item()

            cpc_test = compute_cpc(y_test_tensor, pred_flows_test)
            print(f"🧪 CPC on test set: {cpc_test:.4f}")

            # Optional plot
            plt.figure(figsize=(8, 6))
            plt.scatter(y_test_tensor.cpu().numpy(), pred_flows_test.cpu().numpy(), alpha=0.5, color='royalblue', edgecolor='k')
            plt.xlabel("True Flows (y_ij)")
            plt.ylabel("Predicted Flows (ŷ_ij)")
            plt.title("True vs Predicted Flows on Test Set")
            plt.plot([y_test_tensor.min().cpu().item(), y_test_tensor.max().cpu().item()],
                    [y_test_tensor.min().cpu().item(), y_test_tensor.max().cpu().item()],
                    'r--', label='Perfect Prediction')
            plt.grid(True)
            plt.legend()
            plt.tight_layout()
            plt.show()

    return model, scaler



def compute_cpc(y_true, y_pred):
    min_flow = torch.min(y_true, y_pred)
    numerator = min_flow.sum()
    denominator = y_true.sum() + y_pred.sum()
    return (2 * numerator / (denominator + 1e-9)).item()

def cross_validate_laplacian_nn(df, lampda_val, epoch, device, k=5, dfname='laplacian_nn'):
    
    features = ['Hop','Population_origin', 'Population_destination', 'stations', 
        'Number of Links/Number of Nodes', 'Intersection Count', 'Commercial', 'Education',  'Industrial', 'Parkland',
        'Transport', 'Water', 'stations_origin',  'Number of Links/Number of Nodes_origin',
        'Intersection Count_origin', 'Commercial_origin', 'Education_origin', 'Industrial_origin', 'Parkland_origin',
        'Transport_origin', 'Water_origin', 'Household median age', 'Weekly household income', 'DISTANCE']

    features += [
    'origin_degree', 'dest_degree',
    'origin_closeness', 'dest_closeness',
    'origin_betweenness', 'dest_betweenness',
    'origin_pagerank', 'dest_pagerank',
    'origin_core', 'dest_core']
    
    destinations = df['DESTSA1_2021'].unique()
    destination_to_idx = {d: i for i, d in enumerate(destinations)}
    df['destination_idx'] = df['DESTSA1_2021'].map(destination_to_idx)

    unique_origins = df['ORIGSA1_2021'].unique()
    kf = KFold(n_splits=k, shuffle=True, random_state=42)

    cpc_scores, rmse_scores, nrmse_scores, jsd_scores, pearson_scores = [], [], [], [], []
    best_cpc = -1
    best_result_df = None

    for fold, (train_idx, test_idx) in enumerate(kf.split(unique_origins)):
        origins_train = unique_origins[train_idx]
        origins_test = unique_origins[test_idx]

        df_train = df[df['ORIGSA1_2021'].isin(origins_train)].copy()
        df_test = df[df['ORIGSA1_2021'].isin(origins_test)].copy()

        origin_to_idx_train = {o: i for i, o in enumerate(origins_train)}
        origin_to_idx_test = {o: i for i, o in enumerate(origins_test)}

        df_train['origin_local_idx'] = df_train['ORIGSA1_2021'].map(origin_to_idx_train)
        df_test['origin_local_idx'] = df_test['ORIGSA1_2021'].map(origin_to_idx_test)

        X_train = df_train[features].replace([np.inf, -np.inf], np.nan).fillna(0).values
        y_train = df_train['Weighted_Trips_SA1'].values.reshape(-1, 1)
        X_test = df_test[features].replace([np.inf, -np.inf], np.nan).fillna(0).values
        y_test = df_test['Weighted_Trips_SA1'].values.reshape(-1, 1)

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        X_train_tensor = torch.tensor(X_train_scaled, dtype=torch.float32).to(device)
        y_train_tensor = torch.tensor(y_train, dtype=torch.float32).to(device)
        X_test_tensor = torch.tensor(X_test_scaled, dtype=torch.float32).to(device)
        y_test_tensor = torch.tensor(y_test, dtype=torch.float32).to(device)

        class FlowPredictor(nn.Module):
            def __init__(self, input_dim, hidden_dim):
                super().__init__()
                self.fc1 = nn.Linear(input_dim, hidden_dim)
                self.fc2 = nn.Linear(hidden_dim, 1)

            def forward(self, x):
                return self.fc2(F.relu(self.fc1(x))).squeeze()

        model = FlowPredictor(input_dim=X_train_tensor.shape[1], hidden_dim=8).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

        df_train['O_i'] = df_train.groupby('origin_local_idx')['Weighted_Trips_SA1'].transform('sum')
        O_i_tensor_train = torch.tensor(df_train['O_i'].values, dtype=torch.float32).reshape(-1, 1).to(device)

        n_dest = len(destinations)
        
        adj_matrix_np = create_adj_matrix(df_train, destinations)
        adj_matrix = torch.tensor(adj_matrix_np, dtype=torch.float32).to(device)

        for ep in range(epoch):
            optimizer.zero_grad()
            scores = model(X_train_tensor)
            scores_by_origin = torch.zeros((len(origins_train), len(destinations)), device=device)
            for i, o in enumerate(origins_train):
                mask = df_train['ORIGSA1_2021'] == o
                idxs = np.where(mask.values)[0]
                scores_o = scores[idxs]
                dest_ids = torch.tensor(df_train.iloc[idxs]['destination_idx'].values).to(device)
                probs_o = F.sparsemax(scores_o, dim=0)
                scores_by_origin[i].scatter_(0, dest_ids, probs_o)

            origin_indices = df_train['origin_local_idx'].values
            dest_indices = df_train['destination_idx'].values
            pred_probs = scores_by_origin[origin_indices, dest_indices].reshape(-1, 1)
            pred_flows = pred_probs * O_i_tensor_train

            loss_ce = F.mse_loss(pred_flows, y_train_tensor)
            D = torch.diag(adj_matrix.sum(dim=1))
            L = D - adj_matrix
            loss_lap = torch.trace(scores_by_origin @ L @ scores_by_origin.T)
            loss = loss_ce + lampda_val * loss_lap
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            df_test['O_i'] = df_test.groupby('origin_local_idx')['Weighted_Trips_SA1'].transform('sum')
            O_i_tensor_test = torch.tensor(df_test['O_i'].values, dtype=torch.float32).reshape(-1, 1).to(device)

            scores_test = model(X_test_tensor)
            scores_by_origin_test = torch.zeros((len(origins_test), len(destinations)), device=device)
            for i, o in enumerate(origins_test):
                mask = df_test['ORIGSA1_2021'] == o
                idxs = np.where(mask.values)[0]
                scores_o = scores_test[idxs]
                dest_ids = torch.tensor(df_test.iloc[idxs]['destination_idx'].values).to(device)
                probs_o = F.sparsemax(scores_o, dim=0)
                scores_by_origin_test[i].scatter_(0, dest_ids, probs_o)

            origin_indices_test = df_test['origin_local_idx'].values
            dest_indices_test = df_test['destination_idx'].values
            pred_probs_test = scores_by_origin_test[origin_indices_test, dest_indices_test].reshape(-1, 1)
            pred_flows_test = pred_probs_test * O_i_tensor_test

            y_true = y_test_tensor.cpu().numpy().flatten()
            y_pred = pred_flows_test.cpu().numpy().flatten()

            cpc = compute_cpc(torch.tensor(y_true), torch.tensor(y_pred))
            rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
            nrmse = rmse / (np.mean(y_true) + 1e-9)
            jsd = jensenshannon(y_true / y_true.sum(), y_pred / y_pred.sum(), base=2) ** 2
            pearson_r, _ = pearsonr(y_true, y_pred)

            print(f"\n📈 Fold {fold+1}/{k} - CPC: {cpc:.4f}, RMSE: {rmse:.4f}, NRMSE: {nrmse:.4f}, JSD: {jsd:.4f}, r: {pearson_r:.4f}")

            cpc_scores.append(cpc)
            rmse_scores.append(rmse)
            nrmse_scores.append(nrmse)
            jsd_scores.append(jsd)
            pearson_scores.append(pearson_r)

            if cpc > best_cpc:
                best_cpc = cpc
                best_result_df = df_test[['ORIGSA1_2021', 'DESTSA1_2021']].copy()
                best_result_df['Weighted_Trips_SA1'] = y_true
                best_result_df['predicted_flow'] = y_pred

    print(f"\n✅ Cross-validation Results:")
    print(f"CPC     - Mean: {np.mean(cpc_scores):.4f}, Std: {np.std(cpc_scores):.4f}")
    print(f"RMSE    - Mean: {np.mean(rmse_scores):.4f}, Std: {np.std(rmse_scores):.4f}")
    print(f"NRMSE   - Mean: {np.mean(nrmse_scores):.4f}, Std: {np.std(nrmse_scores):.4f}")
    print(f"JSD     - Mean: {np.mean(jsd_scores):.4f}, Std: {np.std(jsd_scores):.4f}")
    print(f"Pearson - Mean: {np.mean(pearson_scores):.4f}, Std: {np.std(pearson_scores):.4f}")

    if best_result_df is not None:
        save_path = f"{dfname}_results_laplacian.csv"
        best_result_df.to_csv(save_path, index=False)
        print(f"📁 Best result saved to: {save_path}")

    return cpc_scores


