"""Interactive CPU demo for generating and verifying unit cells."""
import numpy as np
import torch
import streamlit as st
import matplotlib.pyplot as plt
from config import *
from model import TinyUNet, DDPM
import solver


@st.cache_resource
def load_system():
    d=np.load(DATA_PATH); checkpoint=torch.load(MODEL_PATH,map_location="cpu",weights_only=False)
    net=TinyUNet(); net.load_state_dict(checkpoint["model"]); net.eval()
    solver.K_POINTS_PER_SEGMENT=int(d["k_points"])
    return DDPM(net,checkpoint["steps"]), d["targets"]


st.set_page_config(page_title="Acoustic Metamaterial Generator",layout="wide")
st.title("Conditional acoustic metamaterial generator")
st.write("Choose a desired solver-estimated band gap. The model proposes eight symmetric unit cells, and the finite-difference solver checks each one.")
try:
    ddpm,labels=load_system()
    width=float(st.slider("Target relative gap width",0.0,float(max(.1,labels[:,0].max())),float(np.median(labels[:,0])),step=.01))
    center=float(st.slider("Target normalized gap center",0.0,float(max(.1,labels[:,1].max())),float(np.median(labels[labels[:,1]>0,1])) if np.any(labels[:,1]>0) else .5,step=.05))
    if st.button("Generate",type="primary"):
        with st.spinner("Sampling and verifying eight candidates on CPU..."):
            with torch.no_grad(): raw=ddpm.sample(torch.tensor([[width,center]],dtype=torch.float32).repeat(8,1),GUIDANCE)
            qs=(raw[:,0].numpy()>0).astype(np.uint8); cells=[solver.mirror(q) for q in qs]
            checked=[solver.response(cell,solver.K_POINTS_PER_SEGMENT)[:2] for cell in cells]
            st.session_state["candidates"]=(cells,checked)
    if "candidates" in st.session_state:
        cells,checked=st.session_state["candidates"]
        cols=st.columns(4)
        for i,(cell,(w,c)) in enumerate(zip(cells,checked)):
            with cols[i%4]:
                st.image(cell*255,caption=f"Candidate {i+1}: width {w:.3f}, center {c:.3f} — {'PASS' if w>0 else 'FAIL'}",clamp=True)
        selected=st.selectbox("Band diagram candidate",range(1,9),format_func=lambda x:f"Candidate {x}")-1
        bands=solver.band_structure(cells[selected],solver.K_POINTS_PER_SEGMENT)
        fig,ax=plt.subplots(figsize=(8,4))
        for row in bands[:6]: ax.plot(row,color="#2463a6")
        ax.set(xlabel="Bloch wave-vector sample",ylabel="Normalized frequency",title=f"Verified width={checked[selected][0]:.3f}, center={checked[selected][1]:.3f}")
        st.pyplot(fig); plt.close(fig)
except FileNotFoundError as e:
    st.error(f"Required project file is missing: {e}. Run data.py and train.py first.")
