from pathlib import Path
import os, tempfile, io, hashlib, zipfile
os.environ.setdefault("TF_NUM_INTRAOP_THREADS","2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS","1")
import streamlit as st
import pandas as pd
from PIL import Image

st.set_page_config(page_title="Cassava · Leaf study",page_icon="🌿",layout="wide")
st.markdown("""<style>
.block-container{max-width:1130px;padding-top:3rem}
.eyebrow{letter-spacing:.16em;color:#297456;font-size:.78rem;font-weight:700}
div[data-testid="stMetricValue"]{color:#22805d;font-weight:650}
</style><div class="eyebrow">CASSAVA &nbsp; / &nbsp; LEAF STUDY</div>""",unsafe_allow_html=True)
st.title("Cassava leaf classifier")
root=Path(__file__).resolve().parent
bundle=root/"CassavaResults.zip"
from core import labels,names,load_models,predict,resize
required=['encoder.keras','head.keras','part0.npy','part1.npy','svm.npz',
          'comparison.csv','predictions.csv','learning.png','confusion.png','epochs.csv']+[x+'.png' for x in labels]

folder=root/'CassavaResults' if (root/'CassavaResults').is_dir() else root
flat=all((folder/name).is_file() for name in required)
if not flat and not bundle.is_file():
    st.info("Extract CassavaResults.zip beside app.py, or upload the complete CassavaResults folder. See README.md.")
    st.stop()

@st.cache_resource(show_spinner="Loading your trained models…")
def read_run(digest):
    if flat:
        return load_models(folder),{f:(folder/f).read_bytes() for f in required if f.endswith(('.csv','.png'))}
    with tempfile.TemporaryDirectory() as temp,zipfile.ZipFile(bundle) as z:
        target=Path(temp)
        for name in required:
            if z.getinfo(name).file_size>100_000_000:
                raise ValueError("Oversized file")
            (target/name).write_bytes(z.read(name))
        return load_models(target),{f:(target/f).read_bytes() for f in required if f.endswith(('.csv','.png'))}
try:
    digest=hashlib.sha256(str([(p.name,p.stat().st_size,p.stat().st_mtime_ns) for p in
                             ([folder/n for n in required] if flat else [bundle])]).encode()).hexdigest()
    models,data=read_run(digest)
except (OSError,ValueError,KeyError,zipfile.BadZipFile,TypeError):
    st.error("Could not load this export. Run the CassavaPro export cell again and replace CassavaResults.zip.")
    st.stop()
st.caption("RBF SVM and EfficientNetB0 CNN  ·  Five classes  ·  Model export "+digest[:8])
compare,report,about=st.tabs(["Compare predictions","Test results","Method & classes"])
with compare:
    left,right=st.columns([1,1.35],gap="large")
    with left:
        upload=st.file_uploader("Upload a leaf image",type=['jpg','jpeg','png','webp'])
        actual=None
        if upload is None:
            actual=st.selectbox("Try a sample by its true label",labels)
        src=io.BytesIO(data[actual+'.png'] if actual else upload.getvalue())
        try:
            with Image.open(src) as im:
                if im.width*im.height>25000000:
                    st.warning("Please select an image under 25 megapixels.")
                    st.stop()
                x=resize(im)
            st.image(x,width=300,caption="Shared model input · 224 × 224 pixels")
        except (OSError,ValueError,Image.DecompressionBombError):
            st.error("Unable to read this image. Please select a valid photo.")
            st.stop()
    with right:
        st.subheader("Predictions")
        a,b=predict(x,models)
        for col,title,i in zip(st.columns(2),['RBF SVM','EfficientNetB0 CNN'],[a,b]):
            with col.container(border=True):
                st.metric(title,labels[i])
                st.write(names[i])
                if actual:
                    st.caption('Correct' if labels[i]==actual else 'Incorrect')
        if a==b:
            st.success("Both classifiers predict "+labels[a]+".")
        else:
            st.warning("The classifiers disagree. Review the leaf before drawing a conclusion.")
        st.caption("For classroom use. Both models always choose a class, even for unrelated photos.")
        row=pd.DataFrame([dict(SVM=labels[a],CNN=labels[b],Actual=actual or "Unknown",Export=digest[:8])])
        st.download_button("Download prediction",row.to_csv(index=False),"prediction.csv","text/csv")
with report:
    scores=pd.read_csv(io.BytesIO(data["comparison.csv"]))
    st.subheader("Held-out test results")
    st.caption(f"Both classifiers were evaluated on the same {int(scores.Total.iloc[0]):,} images.")
    for key in ['Accuracy','Macro_F1']:
        scores[key]=scores[key].map('{:.2%}'.format)
    st.table(scores[['Model','Correct','Total','Accuracy','Macro_F1']].rename(columns={'Macro_F1':'Macro F1'}))
    st.caption("Accuracy counts correct answers. Macro F1 gives each class equal weight.")
    st.image(data['confusion.png'],caption="Confusion matrices · Rows show true classes and columns show predictions.")
    st.image(data['learning.png'],caption="CNN training and validation history")
    st.download_button("Download comparison",data['comparison.csv'],"comparison.csv","text/csv")
with about:
    st.subheader("How the comparison works")
    st.write("A frozen EfficientNetB0 encoder processes the original photo and its horizontal mirror. Both classifiers use the average feature vector. The SVM compares pairs of classes. The neural head selects the largest of five output scores.")
    for tag,name in zip(labels,names):
        st.write(f"**{tag}** · {name}")
    st.markdown("[Cassava dataset and citation](https://www.tensorflow.org/datasets/catalog/cassava)")
