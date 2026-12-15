import streamlit as st
import numpy as np
import plotly.express as px
import torch
from thermopinn.training import load_model
st.set_page_config(page_title="ThermoPINN prototype",layout="wide")
st.title("ThermoPINN · synthetic thermal field")
st.warning("Research prototype. Synthetic model; not validated for battery engineering or safety.")
data=st.text_input("Dataset","data/generated/demo.npz"); checkpoint=st.text_input("Checkpoint","results/demo/model.pt")
if st.button("Load and compare"):
 try:
  model,ck=load_model(checkpoint)
  with np.load(data) as z:
   ids=np.where(z["condition_split"].astype(str)=="test")[0]
   if not len(ids): st.error("No held-out trajectory."); st.stop()
   i=int(ids[0]); ti=len(z["time_s"])//2; X,Y=np.meshgrid(z["x_m"],z["y_m"]); q=np.c_[X.ravel(),Y.ravel(),np.full(X.size,z["time_s"][ti])]
   p=ck["config"]["physics"]; c=torch.tensor(q,dtype=torch.float32); lo=c.new_tensor([0.,0.,0.]); hi=c.new_tensor([p["lx_m"],p["ly_m"],p["duration_s"]]); c=2*(c-lo)/(hi-lo)-1
   with torch.no_grad(): pred=(ck["ambient_k"]+ck["output_scale"]*model(c)).numpy().reshape(Y.shape)
   ref=z["temperature_k"][i,ti]; st.metric("RMSE K",f"{np.sqrt(np.mean((pred-ref)**2)):.5g}")
   st.plotly_chart(px.imshow(pred,origin="lower",title="Predicted temperature K"),use_container_width=True)
   st.plotly_chart(px.imshow(abs(pred-ref),origin="lower",title="Absolute error K"),use_container_width=True)
 except Exception as e: st.exception(e)
