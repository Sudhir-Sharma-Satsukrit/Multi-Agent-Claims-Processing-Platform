import streamlit as st
from datetime import date
from pypdf import PdfReader
from io import BytesIO
from text_extraction import customer_info
from vision import analyse_car_damage
from RAG import indexing, create_llm, create_prompt, generate_answer

st.set_page_config(
    page_title="Car Insurance Claim Assessment",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Theme ----------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] { font-family: Inter, sans-serif; }
    .stApp { background: #070d1b; color: #e8eefc; }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stSidebar"] {
        background: #080f20;
        border-right: 1px solid #1b2941;
    }
    [data-testid="stSidebar"] > div { padding-top: 1.5rem; }
    .brand { font-size: 1.03rem; font-weight: 700; color: #edf4ff; margin-bottom: 2rem; }
    .muted { color: #8fa2c1; }
    .side-label {
        color: #e8eefc; font-size: .83rem; font-weight: 700;
        margin: 1.45rem 0 .55rem 0;
    }
    .side-chip {
        background: #10213d; border: 1px solid #1c3558; color: #b8c9e5;
        padding: .62rem .75rem; border-radius: 9px; margin: .38rem 0;
        font-size: .79rem;
    }
    .pipeline {
        background: #10213d; border: 1px solid #1c3558; color: #c8d7ef;
        padding: .65rem .75rem; border-radius: 9px; margin: .38rem 0;
        font-size: .8rem;
    }
    .hero {
        border: 1px solid #263a5a; border-radius: 18px;
        padding: 2rem 1.4rem 1.7rem; text-align: center;
        background: radial-gradient(ellipse at 50% 0%, #1c4777 0%, #10223d 43%, #0b1426 100%);
        margin: -3rem 0 1.35rem 0;
    }
    .eyebrow {
        display: inline-block; color: #b9d7ff; background: #234c7c;
        border: 1px solid #37689d; border-radius: 30px; padding: .28rem .8rem;
        font-size: .9rem; font-weight: 700; letter-spacing: .12em;
    }
    .hero h1 { color: #f5f8ff; font-size: clamp(1.8rem, 3vw, 2.55rem); margin: .75rem 0 .4rem; }
    .hero p { color: #a9bad4; margin: 0 auto; max-width: 680px; font-size: .92rem; }
    .section-label {
        color: #7fb6ff; font-size: .72rem; letter-spacing: .12em;
        font-weight: 800; margin: 1.15rem 0 .7rem;
    }
    .type-card {
        background: linear-gradient(145deg, #183b65, #102744);
        border: 1px solid #28517e; border-radius: 12px; padding: .95rem .45rem;
        text-align: center; min-height: 82px; color: #edf5ff;
    }
    .type-card strong { display: block; font-size: .88rem; margin-top: .25rem; }
    .type-card span { color: #ffffff; font-size: .73rem; }
    .stTextArea textarea, .stTextInput input, .stNumberInput input,
    .stDateInput input, .stSelectbox div[data-baseweb="select"] {
        background: #0b172a !important; color: #ffffff !important;
        border-color: #405675 !important; border-radius: 9px !important;
    }
    .stTextArea label {
    width: 100%;
    text-align: center !important;
    display: block;
    }
    /* Policy label colour */
    .stSelectbox label,
    .stTextInput label,
    .stTextArea label,
    .stNumberInput label,
    .stDateInput label {
    color: #ffffff !important;
}

    /* Policy card labels */
    .type-card label,
    .type-card strong,
    .type-card span {
        color: #ffffff !important;
    }

     /* Text area styling */
    div[data-testid="stTextArea"] textarea {
        color: white !important;
        background-color: #1E293B !important;
        font-size: 16px !important;
        line-height: 1.6 !important;
    }



    /* Change disabled text area font colour */
    .stTextArea textarea:disabled {
    color: white !important;
    -webkit-text-fill-color: white !important;
    opacity: 1 !important;
    background-color: #1e293b !important;
}


    .stButton > button {
        width: 100%; border: 1px solid #2878e6; border-radius: 10px;
        background: linear-gradient(90deg, #0874ed, #0757c8);
        color: white; font-weight: 700; padding: .78rem 1rem;
        box-shadow: 0 8px 24px #0067df30;
    }
    .stButton > button:hover { border-color: #69adff; background: #126fe0; color: white; }
    div[data-testid="stFileUploader"] section {
        background: #0b172a; border: 1px dashed #456184; border-radius: 10px;
    }
    .result {
        background: #0d1b30; border: 1px solid #2b4567; border-radius: 12px;
        padding: 1rem 1.1rem; margin-top: .8rem;
    }
    .result h3 { margin: 0 0 .55rem; color: #eaf3ff; font-size: 1rem; }
    .small-note { color: #8fa2c1; font-size: .75rem; }


    </style>
    """,
    unsafe_allow_html=True,
)

# ---------- Sidebar ----------
with st.sidebar:
    st.markdown('<div class="brand">🛡️ &nbsp; Motor Claims Desk</div>', unsafe_allow_html=True)
    st.caption("CLAIM WORKSPACE")
    claimant_id = st.text_input("Claim / Policy ID", value="CLM-2026-001")
    st.markdown('<div class="side-label">Powered by</div>', unsafe_allow_html=True)
    for item in ["✦  Document intelligence", "✦  Vision damage review", "✦  Policy rules engine", "✦  Fraud signal checks", "✦  Claims database"]:
        st.markdown(f'<div class="side-chip">{item}</div>', unsafe_allow_html=True)
    st.markdown('<div class="side-label">Assessment pipeline</div>', unsafe_allow_html=True)
    for item in ["◉  Intake & validation", "◉  Policy coverage agent", "◉  Damage assessment agent", "◉  Fraud screening agent", "◉  Final decision report"]:
        st.markdown(f'<div class="pipeline">{item}</div>', unsafe_allow_html=True)
    st.markdown("<br><span class='small-note'>Demo interface · Connect your claims APIs and models for live assessments.</span>", unsafe_allow_html=True)

# ---------- Main content ----------
st.markdown(
    """
    <div class="hero">
      <span class="eyebrow">✦ MULTI-AGENT CLAIMS ASSESSMENT</span>
      <h1>🛡️ Motor Insurance Claim Assessment </h1>
      <p>Specialized assessment agents work together — validating documents, checking policy coverage,
      reviewing reported damage, and preparing a claim assessment summary.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


st.markdown('<div class="section-label">▣ CLAIM DETAILS</div>', unsafe_allow_html=True)

if "show_images" not in st.session_state:
    st.session_state.show_images = False

if "rag_answer" not in st.session_state:
    st.session_state.rag_answer = ""

if "damage_report" not in st.session_state:
    st.session_state.damage_report = ""


vector_store = indexing("../datasets")
llm = create_llm()
prompt = create_prompt()


display_placeholder = st.empty()
output_placeholder = st.empty()


valid_policy_numbers = ["NSM-2601-10482", "NSM-2601-20837", "NSM-2601-31659", "NSM-2601-42713", "NSM-2601-53891"]
policy = st.text_input(
        "Enter your Policy Number",
        placeholder="Please enter your Policy Number...."
    )






  

uploaded_files = st.file_uploader(
        "Upload supporting evidence",
        type=["pdf", "png", "jpg", "jpeg", "docx","txt", "csv", ".xlsx"],
        accept_multiple_files=True,
        help="Add claim forms, invoices, reports, receipts, photos, or other supporting documents.",
    )




st.markdown('<div class="small-note">Accepted formats: PDF, PNG, JPG, JPEG, DOCX. This starter UI stores uploads only for the current Streamlit session.</div>', unsafe_allow_html=True)
assess = st.button("🔎  Assess Insurance Claim", width='stretch')

if assess:
    if not policy.strip():
        st.error("Invalid Policy Number. Please enter a correct policy number.")
       
    else:
        if policy.strip() in valid_policy_numbers:
            st.success("Valid Policy Number")
        
            with display_placeholder.container(border=True):
                col1, col2, col3  = st.columns([0.5, 1.5, 0.5])

                with col1:
                    st.subheader("Claim Details")
                    with st.container(border=True):

                        col4, col5 = st.columns([2, 2])

                        with col4:
                            st.write("**Policyholder Name:**")
                            st.write("**Policy Number:**")
                            st.write("**Insured Vehicle:**")
                            st.write("**Vehicle Registration:**")
                            st.write("**Date of Incident:**")
                            st.write("**Incident Location:**")

                        with col5:
                            st.write(customer_info.get("policy_holder_name", "N/A"))
                            st.write(customer_info.get("policy_number", "N/A"))
                            st.write(customer_info.get("insured_vehicle", "N/A"))
                            st.write(customer_info.get("vehicle_registration", "N/A"))
                            st.write(customer_info.get("date_of_incident", "N/A"))
                            st.write(customer_info.get("incident_location", "N/A"))
                    
                    
                        #category = st.selectbox("Claim category", ["Motor", "Property", "Health", "Travel", "Liability"])
                
                with col2:
                    st.session_state.show_images = True
                    st.subheader("Vehicle Damage Image")
                    if st.session_state.show_images and uploaded_files:

                        for file in uploaded_files:

                            if file.type.startswith("image/"):
                                st.image(
                                file.getvalue(),
                                width='stretch'
                                #caption=file.name
                            )
                                
                with col3:
                    st.subheader("Customer  Incident Summary")
                    with st.container(border=True):
                        st.write(customer_info.get("customer_description", "N/A"))

        
                with st.container(border=True):
                    st.subheader("                                                      Vehicle Damaged Assessment                                                       ")
                    uploaded_images = [
                                file for file in uploaded_files
                                if file.type in ["image/jpeg", "image/png"]
                            ]
                                    
                    damage_report = analyse_car_damage(uploaded_images)
                    st.session_state.damage_report = damage_report
                    if "damage_report" in st.session_state:
                            
                            st.text_area(
                                label = ".",
                                value= damage_report, 
                                height=200,
                                disabled=True,
                                width = 'stretch',
                                label_visibility="collapsed"  
                            )

            with output_placeholder.container(border=True):
                st.subheader("Analysis Summary")
                with st.spinner("Analysing insurance policy..."):
                    result = generate_answer(
                                    policy,
                                    vector_store,
                                    llm,
                                    prompt
                                )
                    

                    st.write(result["answer"])


            st.markdown('<div class="section-label">▣ CLAIM ASSESSMENT WORKSPACE</div>', unsafe_allow_html=True)
            progress = st.progress(0)
            status = st.empty()
            steps = [
                "Validating claim information...",
                "Reviewing policy details...",
                "Preparing evidence review...",
                "Compiling assessment summary...",
            ]
            for i, step in enumerate(steps, start=1):
                status.info(step)
                progress.progress(i * 25)
            status.success("Claim Assessment Completed.")




