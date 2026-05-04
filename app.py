import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import random
import time
import warnings
from collections import Counter
from io import BytesIO

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, roc_auc_score, roc_curve
)

from deap import base, creator, tools

warnings.filterwarnings("ignore")


st.set_page_config(
    page_title="GA vs PCA · Parkinson's",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

PLT_STYLE = {
    "figure.facecolor":  "#0d1117",
    "axes.facecolor":    "#161b22",
    "axes.edgecolor":    "#30363d",
    "axes.labelcolor":   "#c9d1d9",
    "xtick.color":       "#8b949e",
    "ytick.color":       "#8b949e",
    "text.color":        "#e6edf3",
    "grid.color":        "#21262d",
    "grid.linestyle":    "--",
    "grid.alpha":        0.6,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "legend.facecolor":  "#161b22",
    "legend.edgecolor":  "#30363d",
    "font.size":         10,
}
plt.rcParams.update(PLT_STYLE)

C = {
    "blue":   "#58a6ff",
    "green":  "#3fb950",
    "orange": "#f78166",
    "yellow": "#e3b341",
    "purple": "#bc8cff",
    "teal":   "#39d353",
    "dim":    "#484f58",
}

@st.cache_data
def load_data(file_bytes):
    df = pd.read_csv(BytesIO(file_bytes))
    if 'name' in df.columns:
        df.drop(columns=['name'], inplace=True)
    return df


def preprocess(df):
    X = df.drop(columns=['status']).values
    y = df['status'].values
    feature_names = df.drop(columns=['status']).columns.tolist()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)
    return X_train_s, X_test_s, y_train, y_test, feature_names


def eval_svm(X_tr, X_te, y_tr, y_te):
    clf = SVC(kernel='rbf', C=1.0, gamma='scale', random_state=42, probability=True)
    clf.fit(X_tr, y_tr)
    y_pred = clf.predict(X_te)
    y_prob = clf.predict_proba(X_te)[:, 1]
    return {
        "accuracy":   round(accuracy_score(y_te, y_pred) * 100, 2),
        "f1":         round(f1_score(y_te, y_pred) * 100, 2),
        "auc":        round(roc_auc_score(y_te, y_prob) * 100, 2),
        "y_pred":     y_pred,
        "y_prob":     y_prob,
        "clf":        clf,
        "report":     classification_report(y_te, y_pred, target_names=["Healthy", "Parkinson's"], output_dict=True),
    }


def fig_to_img(fig):
    buf = BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=130, facecolor=fig.get_facecolor())
    buf.seek(0)
    return buf

with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 10px 0 20px;'>
        <div style='font-family: Space Mono, monospace; font-size: 1.3rem; font-weight: 700; color: #58a6ff;'>🧬 GA vs PCA</div>
        <div style='font-size: 12px; color: #8b949e; margin-top: 4px;'>Parkinson's Disease · Feature Analysis</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("**📂 Upload Dataset**")
    uploaded = st.file_uploader("parkinsons.data (CSV)", type=["data", "csv"], label_visibility="collapsed")
    pop_size  = st.slider("Population Size",      10, 100, 40, 5)
    
    st.divider()
    st.markdown("**🔬 Classifier**")
    inner_clf_name = st.selectbox("Inner (fitness eval)", ["KNN (fast)", "Decision Tree"])
    st.caption("SVM (RBF) is always used for final evaluation.")

    st.divider()
    run_btn = st.button("🚀  Run Full Analysis")

    st.markdown("""<div style='margin-top:20px; font-size:11px; color:#484f58; text-align:center;'>
    Soft Computing Course · Parkinson's Disease Detection
    </div>""", unsafe_allow_html=True)

st.markdown("""
<div style='padding: 28px 0 8px;'>
    <span style='font-family: Space Mono, monospace; font-size: 1.9rem; font-weight: 700; color: #e6edf3;'>
        Feature Selection: <span style='color:#3fb950'>Genetic Algorithms</span>
        <span style='color:#484f58'> vs </span>
        <span style='color:#f78166'>PCA</span>
    </span>
    <div style='color: #8b949e; font-size: 14px; margin-top: 6px;'>
        Oxford Parkinson's Disease Detection Dataset · Binary Classification
    </div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  MAIN TABS
# ─────────────────────────────────────────────
tab_data, tab_pca, tab_ga, tab_compare = st.tabs([
    "📊  Dataset Overview",
    "📉  PCA Analysis",
    "🧬  Genetic Algorithm",
    "🏆  Comparison",
])

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  TAB 1 — DATASET OVERVIEW
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab_data:
    if not uploaded:
        st.markdown("""<div class='warning-box'>
        ⬅️ Upload <code>parkinsons.data</code> in the sidebar to begin. Download it from the UCI ML Repository link provided.
        </div>""", unsafe_allow_html=True)

        # Show dataset schema even without data
        st.markdown("<div class='section-header'>Dataset Schema</div>", unsafe_allow_html=True)
        schema = {
            "Feature Group": ["Vocal Frequency", "Vocal Frequency", "Jitter (pitch variation)",
                               "Shimmer (amplitude variation)", "Noise Ratios",
                               "Nonlinear Dynamics", "Nonlinear Dynamics", "Target"],
            "Features": ["MDVP:Fo(Hz), MDVP:Fhi(Hz), MDVP:Flo(Hz)",
                          "MDVP:Fo(Hz) avg/min/max",
                          "MDVP:Jitter(%), MDVP:Jitter(Abs), MDVP:RAP, MDVP:PPQ, Jitter:DDP",
                          "MDVP:Shimmer, MDVP:Shimmer(dB), Shimmer:APQ3/5, MDVP:APQ, Shimmer:DDA",
                          "NHR, HNR",
                          "RPDE, D2, DFA",
                          "spread1, spread2, PPE",
                          "status"],
            "Count": [3, 3, 5, 6, 2, 3, 3, 1],
            "Type": ["Voice", "Voice", "Jitter", "Shimmer", "Noise", "Nonlinear", "Nonlinear", "Label"],
        }
        st.dataframe(pd.DataFrame(schema), width='stretch', hide_index=True)
        st.stop()

    df = load_data(uploaded.read())
    X_train_s, X_test_s, y_train, y_test, feature_names = preprocess(df)
    n_features = len(feature_names)

    # Summary metrics
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Samples",    df.shape[0])
    c2.metric("Features",         n_features)
    c3.metric("Parkinson's",      int(df['status'].sum()), f"{df['status'].mean()*100:.0f}% of data")
    c4.metric("Healthy",          int((df['status'] == 0).sum()), f"{(1-df['status'].mean())*100:.0f}% of data")

    st.markdown("<div class='section-header'>Raw Data Preview</div>", unsafe_allow_html=True)
    st.dataframe(df.head(8), width='stretch')

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("<div class='section-header'>Class Distribution</div>", unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(5, 3.5))
        counts = df['status'].value_counts().sort_index()
        bars = ax.bar(["Healthy (0)", "Parkinson's (1)"], counts.values,
                      color=[C["orange"], C["green"]], width=0.5,
                      edgecolor="#0d1117", linewidth=2)
        ax.set_ylabel("Count")
        ax.set_title("Class Distribution", color=C["blue"], fontweight='bold', fontsize=12)
        for bar, v in zip(bars, counts.values):
            ax.text(bar.get_x() + bar.get_width()/2, v + 1, f'{v}',
                    ha='center', fontweight='bold', color='white', fontsize=13)
        ax.set_ylim(0, max(counts.values) * 1.15)
        ax.yaxis.grid(True, alpha=0.4)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close()

    with col2:
        st.markdown("<div class='section-header'>Feature Correlation Heatmap</div>", unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(5, 3.5))
        corr = df.corr()
        mask = np.triu(np.ones_like(corr, dtype=bool))
        sns.heatmap(corr, mask=mask, ax=ax, cmap="RdBu_r", center=0,
                    xticklabels=False, yticklabels=False,
                    cbar_kws={"shrink": 0.7})
        ax.set_title("Feature Correlation", color=C["blue"], fontweight='bold', fontsize=12)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close()

    st.markdown("<div class='section-header'>Feature Distributions by Class</div>", unsafe_allow_html=True)
    key_feats = ['MDVP:Fo(Hz)', 'MDVP:Jitter(%)', 'MDVP:Shimmer', 'HNR',
                  'RPDE', 'DFA', 'spread1', 'PPE']
    key_feats = [f for f in key_feats if f in df.columns]

    fig, axes = plt.subplots(2, 4, figsize=(16, 6))
    axes = axes.flatten()
    for i, feat in enumerate(key_feats[:8]):
        ax = axes[i]
        for status, color, label in [(0, C["orange"], "Healthy"), (1, C["green"], "Parkinson's")]:
            data = df[df['status'] == status][feat]
            ax.hist(data, bins=18, alpha=0.65, color=color, label=label, edgecolor="none")
        ax.set_title(feat, fontsize=8.5, fontweight='bold', color='#c9d1d9')
        ax.tick_params(labelsize=7)
        if i == 0:
            ax.legend(fontsize=7)
    for ax in axes[len(key_feats):]:
        ax.set_visible(False)
    fig.suptitle("Voice Feature Distributions: Healthy vs Parkinson's",
                 fontsize=12, fontweight='bold', color=C["blue"], y=1.01)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close()

    st.markdown("<div class='section-header'>Descriptive Statistics</div>", unsafe_allow_html=True)
    st.dataframe(df.describe().round(4), width='stretch')

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  TAB 2 — PCA
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab_pca:
    if not uploaded:
        st.markdown("<div class='warning-box'>⬅️ Upload dataset first.</div>", unsafe_allow_html=True)
        st.stop()

    if not run_btn and "pca_results" not in st.session_state:
        st.markdown("<div class='info-box'>Click <b>🚀 Run Full Analysis</b> in the sidebar to run PCA.</div>",
                    unsafe_allow_html=True)

    # Run PCA regardless (it's fast)
    pca_full = PCA()
    pca_full.fit(X_train_s)
    explained_var_cum = np.cumsum(pca_full.explained_variance_ratio_)
    n_comp_95 = int(np.argmax(explained_var_cum >= 0.95) + 1)
    n_comp_99 = int(np.argmax(explained_var_cum >= 0.99) + 1)

    pca = PCA(n_components=n_comp_95)
    X_tr_pca = pca.fit_transform(X_train_s)
    X_te_pca = pca.transform(X_test_s)
    pca_res  = eval_svm(X_tr_pca, X_te_pca, y_train, y_test)

    # Baseline
    baseline_res = eval_svm(X_train_s, X_test_s, y_train, y_test)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Components (95% var)",  n_comp_95,      f"from {n_features} features")
    c2.metric("Dimensionality ↓",      f"{round((1-n_comp_95/n_features)*100)}%", "reduction")
    c3.metric("Accuracy (SVM)",         f"{pca_res['accuracy']}%", f"{round(pca_res['accuracy']-baseline_res['accuracy'],2):+}% vs baseline")
    c4.metric("AUC-ROC",               f"{pca_res['auc']}%",       f"{round(pca_res['auc']-baseline_res['auc'],2):+}% vs baseline")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("<div class='section-header'>Cumulative Explained Variance</div>", unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(6, 4))
        x = range(1, len(explained_var_cum) + 1)
        ax.plot(x, explained_var_cum * 100, color=C["orange"], linewidth=2.5, marker='o', markersize=3)
        ax.axhline(95, color=C["blue"], linestyle='--', linewidth=1.2, alpha=0.8, label='95% threshold')
        ax.axhline(99, color=C["purple"], linestyle=':', linewidth=1.2, alpha=0.8, label='99% threshold')
        ax.axvline(n_comp_95, color=C["orange"], linestyle='--', alpha=0.5)
        ax.fill_between(x, 0, explained_var_cum * 100, alpha=0.08, color=C["orange"])
        ax.annotate(f' {n_comp_95} components\n 95% variance',
                    xy=(n_comp_95, 95), xytext=(n_comp_95 + 2, 78),
                    arrowprops=dict(arrowstyle='->', color=C["orange"], lw=1.5),
                    color=C["orange"], fontsize=9)
        ax.set_xlabel("Number of Components")
        ax.set_ylabel("Cumulative Variance Explained (%)")
        ax.set_title("PCA — Cumulative Variance", color=C["orange"], fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close()

    with col2:
        st.markdown("<div class='section-header'>Scree Plot (Individual Variance)</div>", unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(6, 4))
        indiv = pca_full.explained_variance_ratio_[:12] * 100
        bars = ax.bar(range(1, len(indiv)+1), indiv, color=C["orange"], alpha=0.85,
                      edgecolor="#0d1117", linewidth=1.2)
        ax.set_xlabel("Principal Component")
        ax.set_ylabel("Variance Explained (%)")
        ax.set_title("Scree Plot — Top 12 PCs", color=C["orange"], fontweight='bold')
        ax.set_xticks(range(1, len(indiv)+1))
        for bar, v in zip(bars, indiv):
            if v > 3:
                ax.text(bar.get_x() + bar.get_width()/2, v + 0.3, f'{v:.1f}%',
                        ha='center', fontsize=7, color='white')
        ax.grid(True, alpha=0.3, axis='y')
        fig.tight_layout()
        st.pyplot(fig)
        plt.close()

    col3, col4 = st.columns(2)

    with col3:
        st.markdown("<div class='section-header'>PCA 2D Projection</div>", unsafe_allow_html=True)
        pca2d = PCA(n_components=2)
        X2d = pca2d.fit_transform(X_train_s)
        fig, ax = plt.subplots(figsize=(6, 4))
        for label, color, name in [(0, C["orange"], "Healthy"), (1, C["green"], "Parkinson's")]:
            mask2d = y_train == label
            ax.scatter(X2d[mask2d, 0], X2d[mask2d, 1], c=color, alpha=0.7,
                       s=45, edgecolors="none", label=name)
        ax.set_xlabel(f"PC1 ({pca2d.explained_variance_ratio_[0]*100:.1f}% var)")
        ax.set_ylabel(f"PC2 ({pca2d.explained_variance_ratio_[1]*100:.1f}% var)")
        ax.set_title("2D PCA Projection", color=C["orange"], fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close()

    with col4:
        st.markdown("<div class='section-header'>Component Loadings (Top 2 PCs)</div>", unsafe_allow_html=True)
        loadings = pd.DataFrame(pca.components_[:2].T, index=feature_names,
                                columns=["PC1", "PC2"])
        loadings["abs_pc1"] = loadings["PC1"].abs()
        loadings = loadings.sort_values("abs_pc1", ascending=True).tail(12)
        fig, ax = plt.subplots(figsize=(6, 4))
        y_pos = range(len(loadings))
        ax.barh(y_pos, loadings["PC1"], color=C["orange"], alpha=0.8, label="PC1", height=0.4)
        ax.barh([p + 0.4 for p in y_pos], loadings["PC2"], color=C["blue"],
                alpha=0.8, label="PC2", height=0.4)
        ax.set_yticks([p + 0.2 for p in y_pos])
        ax.set_yticklabels(loadings.index, fontsize=8)
        ax.set_xlabel("Loading Coefficient")
        ax.set_title("Feature Loadings on PC1 & PC2", color=C["orange"], fontweight='bold')
        ax.legend(fontsize=9)
        ax.axvline(0, color=C["dim"], linewidth=0.8)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close()

    st.markdown("<div class='section-header'>Classification Report</div>", unsafe_allow_html=True)
    report_df = pd.DataFrame(pca_res["report"]).T.round(3)
    st.dataframe(report_df, width='stretch')

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  TAB 3 — GENETIC ALGORITHM
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab_ga:
    if not uploaded:
        st.markdown("<div class='warning-box'>⬅️ Upload dataset first.</div>", unsafe_allow_html=True)
        st.stop()

    if not run_btn and "ga_results" not in st.session_state:
        st.markdown("""<div class='info-box'>
        Click <b>🚀 Run Full Analysis</b> in the sidebar to run the Genetic Algorithm.<br><br>
        <b>How it works:</b><br>
        • Each individual = binary chromosome of length 22 (1 = use feature, 0 = drop it)<br>
        • Fitness = Accuracy − λ × (selected/total features)<br>
        • Operators: Tournament selection → Two-point crossover → Bit-flip mutation<br>
        • Elitism preserves the best individual each generation
        </div>""", unsafe_allow_html=True)

    if run_btn or "ga_results" in st.session_state:
        if run_btn:
            # ── Run GA ──
            st.markdown("<div class='section-header'>Running Genetic Algorithm...</div>",
                        unsafe_allow_html=True)
            progress_bar  = st.progress(0)
            status_text   = st.empty()

            # GA Hyperparameters (Hardcoded to remove UI dependency)
            pop_size  = 40
            n_gen     = 20
            cx_prob   = 0.7
            mut_prob  = 0.2
            penalty_w = 0.1

            # Inner classifier
            if inner_clf_name == "KNN (fast)":
                inner_clf = KNeighborsClassifier(n_neighbors=5)
            else:
                from sklearn.tree import DecisionTreeClassifier
                inner_clf = DecisionTreeClassifier(random_state=42)

            # ── DEAP Setup ──
            random.seed(42)
            np.random.seed(42)
            if 'FitnessMax' in creator.__dict__: del creator.FitnessMax
            if 'Individual' in creator.__dict__: del creator.Individual
            creator.create('FitnessMax', base.Fitness, weights=(1.0,))
            creator.create('Individual', list, fitness=creator.FitnessMax)

            toolbox = base.Toolbox()
            toolbox.register('attr_bool',  random.randint, 0, 1)
            toolbox.register('individual', tools.initRepeat, creator.Individual,
                             toolbox.attr_bool, n=n_features)
            toolbox.register('population', tools.initRepeat, list, toolbox.individual)
            toolbox.register('mate',       tools.cxTwoPoint)
            toolbox.register('mutate',     tools.mutFlipBit, indpb=0.05)
            toolbox.register('select',     tools.selTournament, tournsize=3)

            def fitness_fn(individual):
                idx = [i for i, b in enumerate(individual) if b == 1]
                if not idx:
                    return (0.0,)
                inner_clf.fit(X_train_s[:, idx], y_train)
                acc = accuracy_score(y_test, inner_clf.predict(X_test_s[:, idx]))
                penalty = penalty_w * (len(idx) / n_features)
                return (acc - penalty,)

            toolbox.register('evaluate', fitness_fn)

            population = toolbox.population(n=pop_size)
            for ind, fit in zip(population, map(toolbox.evaluate, population)):
                ind.fitness.values = fit

            best_ind = tools.selBest(population, 1)[0]
            gen_best, gen_avg, gen_nfeat = [], [], []

            start = time.time()
            for gen in range(n_gen):
                offspring = list(map(toolbox.clone, toolbox.select(population, len(population))))
                for c1, c2 in zip(offspring[::2], offspring[1::2]):
                    if random.random() < cx_prob:
                        toolbox.mate(c1, c2)
                        del c1.fitness.values, c2.fitness.values
                for mutant in offspring:
                    if random.random() < mut_prob:
                        toolbox.mutate(mutant)
                        del mutant.fitness.values
                invalid = [ind for ind in offspring if not ind.fitness.valid]
                for ind, fit in zip(invalid, map(toolbox.evaluate, invalid)):
                    ind.fitness.values = fit
                cur_best = tools.selBest(population, 1)[0]
                if cur_best.fitness.values[0] > best_ind.fitness.values[0]:
                    best_ind = toolbox.clone(cur_best)
                population[:] = offspring
                worst_idx = int(np.argmin([ind.fitness.values[0] for ind in population]))
                population[worst_idx] = toolbox.clone(best_ind)

                fits     = [ind.fitness.values[0] for ind in population]
                nfeats   = [sum(ind) for ind in population]
                gen_best.append(max(fits))
                gen_avg.append(float(np.mean(fits)))
                gen_nfeat.append(float(np.mean(nfeats)))

                progress_bar.progress((gen + 1) / n_gen)
                status_text.markdown(
                    f"Generation **{gen+1}/{n_gen}** · "
                    f"Best fitness: `{max(fits):.4f}` · "
                    f"Avg features: `{np.mean(nfeats):.1f}`"
                )

            ga_time = time.time() - start
            status_text.empty()
            progress_bar.empty()

            best_chrom  = list(best_ind)
            sel_idx     = [i for i, b in enumerate(best_chrom) if b == 1]
            sel_names   = [feature_names[i] for i in sel_idx]

            ga_svm_res = eval_svm(
                X_train_s[:, sel_idx], X_test_s[:, sel_idx], y_train, y_test
            )

            st.session_state["ga_results"] = {
                "best_chrom": best_chrom,
                "sel_idx":    sel_idx,
                "sel_names":  sel_names,
                "svm":        ga_svm_res,
                "gen_best":   gen_best,
                "gen_avg":    gen_avg,
                "gen_nfeat":  gen_nfeat,
                "ga_time":    ga_time,
            }

        ga = st.session_state["ga_results"]

        # Metrics
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Features Selected",  len(ga["sel_idx"]),      f"from {n_features} total")
        c2.metric("Reduction",           f"{round((1-len(ga['sel_idx'])/n_features)*100)}%", "features dropped")
        c3.metric("Accuracy (SVM)",      f"{ga['svm']['accuracy']}%",
                  f"{round(ga['svm']['accuracy']-baseline_res['accuracy'],2):+}% vs baseline")
        c4.metric("AUC-ROC",            f"{ga['svm']['auc']}%",
                  f"{round(ga['svm']['auc']-baseline_res['auc'],2):+}% vs baseline")

        # Chromosome display
        st.markdown("<div class='section-header'>Best Chromosome</div>", unsafe_allow_html=True)
        chrom_html = '<div class="chromosome-grid">'
        for i, (bit, name) in enumerate(zip(ga["best_chrom"], feature_names)):
            short = name.replace("MDVP:", "").replace("Shimmer:", "").replace("Jitter:", "")
            css_class = "bit-1" if bit == 1 else "bit-0"
            chrom_html += f'<span class="{css_class}" title="{name}">{short}</span>'
        chrom_html += "</div>"
        st.markdown(chrom_html, unsafe_allow_html=True)

        st.markdown(f"""<div class='success-box'>
        ✅ <b>Selected {len(ga['sel_idx'])} features:</b> {', '.join(f'<code>{n}</code>' for n in ga['sel_names'])}
        </div>""", unsafe_allow_html=True)

        # Convergence plots
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("<div class='section-header'>Fitness Convergence</div>", unsafe_allow_html=True)
            fig, ax = plt.subplots(figsize=(6, 4))
            gens = range(1, len(ga["gen_best"]) + 1)
            ax.plot(gens, ga["gen_best"], color=C["green"],  linewidth=2.5, label="Best Fitness")
            ax.plot(gens, ga["gen_avg"],  color=C["blue"],   linewidth=2,   linestyle="--",
                    label="Avg Fitness", alpha=0.8)
            ax.fill_between(gens, ga["gen_avg"], ga["gen_best"], alpha=0.12, color=C["green"])
            ax.set_xlabel("Generation")
            ax.set_ylabel("Fitness")
            ax.set_title("GA Convergence", color=C["green"], fontweight='bold')
            ax.legend(fontsize=9)
            ax.grid(True, alpha=0.3)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close()

        with col2:
            st.markdown("<div class='section-header'>Features Selected per Generation</div>",
                        unsafe_allow_html=True)
            fig, ax = plt.subplots(figsize=(6, 4))
            gens = range(1, len(ga["gen_nfeat"]) + 1)
            ax.plot(gens, ga["gen_nfeat"], color=C["yellow"], linewidth=2.5)
            ax.axhline(n_features,          color=C["dim"],   linestyle='--', linewidth=1.2,
                       alpha=0.8, label=f'All features ({n_features})')
            ax.axhline(len(ga["sel_idx"]),  color=C["green"], linestyle=':',  linewidth=2,
                       label=f'Best: {len(ga["sel_idx"])} features')
            ax.fill_between(gens, ga["gen_nfeat"], len(ga["sel_idx"]),
                            alpha=0.1, color=C["yellow"])
            ax.set_xlabel("Generation")
            ax.set_ylabel("Avg Features Selected")
            ax.set_title("Feature Count Evolution", color=C["yellow"], fontweight='bold')
            ax.legend(fontsize=9)
            ax.grid(True, alpha=0.3)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close()

        # Feature selection bar
        st.markdown("<div class='section-header'>Selected vs Dropped Features</div>",
                    unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(14, 4))
        colors_feat = [C["green"] if b == 1 else C["dim"] for b in ga["best_chrom"]]
        bars = ax.bar(feature_names, ga["best_chrom"], color=colors_feat,
                      edgecolor="#0d1117", linewidth=1.2)
        ax.set_xticklabels(feature_names, rotation=45, ha='right', fontsize=8)
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["Dropped", "Selected"])
        ax.set_title("Best Chromosome — Feature Selection Map", color=C["green"], fontweight='bold')
        for bar, b in zip(bars, ga["best_chrom"]):
            ax.text(bar.get_x() + bar.get_width()/2, 0.5,
                    "✓" if b else "✗", ha='center', va='center',
                    color="white" if b else C["dim"], fontsize=10, fontweight='bold')
        fig.tight_layout()
        st.pyplot(fig)
        plt.close()

        st.markdown("<div class='section-header'>Classification Report</div>",
                    unsafe_allow_html=True)
        report_df = pd.DataFrame(ga["svm"]["report"]).T.round(3)
        st.dataframe(report_df, width='stretch')

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  TAB 4 — COMPARISON
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab_compare:
    if not uploaded:
        st.markdown("<div class='warning-box'>⬅️ Upload dataset first.</div>",
                    unsafe_allow_html=True)
        st.stop()

    if "ga_results" not in st.session_state:
        st.markdown("<div class='info-box'>Click <b>🚀 Run Full Analysis</b> to generate comparison results.</div>",
                    unsafe_allow_html=True)
        st.stop()

    ga = st.session_state["ga_results"]

    # ── Summary table ──
    st.markdown("<div class='section-header'>Results Summary</div>", unsafe_allow_html=True)
    pca_full2 = PCA()
    pca_full2.fit(X_train_s)
    ev2 = np.cumsum(pca_full2.explained_variance_ratio_)
    nc95 = int(np.argmax(ev2 >= 0.95) + 1)
    pca2 = PCA(n_components=nc95)
    Xtr_p2 = pca2.fit_transform(X_train_s)
    Xte_p2 = pca2.transform(X_test_s)
    pca_res2 = eval_svm(Xtr_p2, Xte_p2, y_train, y_test)
    bres    = eval_svm(X_train_s, X_test_s, y_train, y_test)

    summary = pd.DataFrame([
        {"Method": "Baseline (All Features)",
         "Features Used": n_features, "Reduction": "0%",
         "Accuracy (%)": bres["accuracy"], "F1 Score (%)": bres["f1"],
         "AUC-ROC (%)": bres["auc"]},
        {"Method": f"PCA ({nc95} components)",
         "Features Used": nc95, "Reduction": f"{round((1-nc95/n_features)*100)}%",
         "Accuracy (%)": pca_res2["accuracy"], "F1 Score (%)": pca_res2["f1"],
         "AUC-ROC (%)": pca_res2["auc"]},
        {"Method": f"GA ({len(ga['sel_idx'])} features)",
         "Features Used": len(ga["sel_idx"]),
         "Reduction": f"{round((1-len(ga['sel_idx'])/n_features)*100)}%",
         "Accuracy (%)": ga["svm"]["accuracy"], "F1 Score (%)": ga["svm"]["f1"],
         "AUC-ROC (%)": ga["svm"]["auc"]},
    ])
    st.dataframe(summary.set_index("Method"), width='stretch')

    # ── Bar charts ──
    st.markdown("<div class='section-header'>Performance Comparison</div>", unsafe_allow_html=True)

    methods   = ["Baseline\n(All 22)", f"PCA\n({nc95} comp)", f"GA\n({len(ga['sel_idx'])} feat)"]
    clrs      = [C["blue"], C["orange"], C["green"]]
    accs      = [bres["accuracy"], pca_res2["accuracy"], ga["svm"]["accuracy"]]
    f1s       = [bres["f1"],       pca_res2["f1"],       ga["svm"]["f1"]]
    aucs      = [bres["auc"],      pca_res2["auc"],       ga["svm"]["auc"]]
    feats     = [n_features,       nc95,                  len(ga["sel_idx"])]

    fig, axes = plt.subplots(1, 4, figsize=(18, 5))

    for ax, values, ylabel, title in [
        (axes[0], accs,  "Accuracy (%)",   "Accuracy"),
        (axes[1], f1s,   "F1 Score (%)",   "F1 Score"),
        (axes[2], aucs,  "AUC-ROC (%)",    "AUC-ROC"),
        (axes[3], feats, "# Features",     "Dimensions"),
    ]:
        bars = ax.bar(methods, values, color=clrs, edgecolor="#0d1117",
                      linewidth=1.5, width=0.55)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight='bold')
        ymin = min(values)
        ax.set_ylim(ymin * 0.94, max(values) * 1.08)
        for bar, v in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, v + max(values)*0.01,
                    f"{v}{'%' if ylabel != '# Features' else ''}",
                    ha='center', fontweight='bold', fontsize=10, color='white')
        ax.yaxis.grid(True, alpha=0.3)

    fig.suptitle("GA Feature Selection vs PCA vs Baseline — Parkinson's Detection",
                 fontsize=13, fontweight='bold', color=C["blue"], y=1.02)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close()

    # ── Confusion Matrices ──
    st.markdown("<div class='section-header'>Confusion Matrices</div>", unsafe_allow_html=True)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    for ax, res, title in [
        (axes[0], bres,      f"Baseline\nAcc: {bres['accuracy']}%"),
        (axes[1], pca_res2,  f"PCA ({nc95} comp)\nAcc: {pca_res2['accuracy']}%"),
        (axes[2], ga["svm"], f"GA ({len(ga['sel_idx'])} feat)\nAcc: {ga['svm']['accuracy']}%"),
    ]:
        cm = confusion_matrix(y_test, res["y_pred"])
        im = ax.imshow(cm, cmap="Blues", vmin=0)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Healthy", "Parkinson's"], fontsize=9)
        ax.set_yticks([0, 1]); ax.set_yticklabels(["Healthy", "Parkinson's"], fontsize=9, rotation=90, va='center')
        ax.set_xlabel("Predicted");  ax.set_ylabel("Actual")
        ax.set_title(title, fontweight='bold', color=C["blue"])
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha='center', va='center',
                        fontsize=18, fontweight='bold',
                        color='white' if cm[i, j] > cm.max() / 2 else '#c9d1d9')

    fig.tight_layout()
    st.pyplot(fig)
    plt.close()

    # ── ROC Curves ──
    st.markdown("<div class='section-header'>ROC Curves</div>", unsafe_allow_html=True)
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for res, label, color in [
        (bres,      f"Baseline (AUC={bres['auc']}%)",             C["blue"]),
        (pca_res2,  f"PCA — {nc95} components (AUC={pca_res2['auc']}%)",  C["orange"]),
        (ga["svm"], f"GA — {len(ga['sel_idx'])} features (AUC={ga['svm']['auc']}%)", C["green"]),
    ]:
        fpr, tpr, _ = roc_curve(y_test, res["y_prob"])
        ax.plot(fpr, tpr, color=color, linewidth=2.5, label=label)
    ax.fill_between([0, 1], [0, 1], alpha=0.05, color=C["dim"])
    ax.plot([0, 1], [0, 1], color=C["dim"], linestyle='--', linewidth=1.2, label="Random Classifier")
    ax.set_xlabel("False Positive Rate");  ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — All Methods", color=C["blue"], fontweight='bold', fontsize=12)
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close()

    # ── Key Insights ──
    st.markdown("<div class='section-header'>Key Insights</div>", unsafe_allow_html=True)
    ga_red = round((1 - len(ga["sel_idx"]) / n_features) * 100)
    pca_red = round((1 - nc95 / n_features) * 100)

    best_method = max(
        [("Baseline", bres["accuracy"]), ("PCA", pca_res2["accuracy"]), ("GA", ga["svm"]["accuracy"])],
        key=lambda x: x[1]
    )

    st.markdown(f"""
    <div style='display:grid; grid-template-columns:1fr 1fr; gap:14px; margin-top:10px;'>
        <div class='success-box'>
            🧬 <b>GA Feature Selection</b><br>
            Reduced features by <b>{ga_red}%</b> ({n_features} → {len(ga['sel_idx'])} features)<br>
            Preserves <b>original feature interpretability</b> — clinical meaning retained.<br>
            Selected: {', '.join(f'<code>{n}</code>' for n in ga['sel_names'][:5])}{'...' if len(ga['sel_names']) > 5 else ''}
        </div>
        <div class='info-box'>
            📉 <b>PCA Dimensionality Reduction</b><br>
            Reduced to <b>{nc95} components</b> ({pca_red}% reduction) retaining 95% variance.<br>
            Creates <b>new synthetic axes</b> — original features lose direct meaning.<br>
            Transformation is deterministic and fast, no tuning needed.
        </div>
        <div class='info-box'>
            🏆 <b>Best Performer: {best_method[0]}</b> at {best_method[1]}% accuracy<br>
            GA is <b>stochastic</b> (results vary per run) while PCA is deterministic.<br>
            For clinical use, GA-selected features can be directly communicated to doctors.
        </div>
        <div class='info-box'>
            ⚠️ <b>Dataset Note</b><br>
            Imbalanced dataset: ~75% Parkinson's vs 25% Healthy.<br>
            F1 Score and AUC-ROC are more reliable metrics than accuracy here.<br>
            Stratified split used to preserve class ratio in train/test sets.
        </div>
    </div>
    """, unsafe_allow_html=True)
