import io
import json
import time
import requests
import pandas as pd
import streamlit as st
from fpdf import FPDF
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

st.set_page_config(
    page_title="QuoteSync AI — B2B Vendor Quote & Invoice Comparison",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Özel CSS ile profesyonel SaaS görünümü
st.markdown("""
<style>
    .main-header {font-size: 2.3rem; font-weight: 800; margin-bottom: 0.2rem;}
    .sub-header {font-size: 1.1rem; color: #9ca3af; margin-bottom: 1.5rem;}
    .trust-badge {
        background-color: rgba(16, 185, 129, 0.1);
        border: 1px solid rgba(16, 185, 129, 0.3);
        padding: 0.6rem 1rem;
        border-radius: 8px;
        font-size: 0.9rem;
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# Session state başlatma
if "free_uses_left" not in st.session_state:
    st.session_state.free_uses_left = 3
if "is_pro" not in st.session_state:
    st.session_state.is_pro = False
if "demo_files" not in st.session_state:
    st.session_state.demo_files = []

# Polar.sh Lisans Doğrulama Fonksiyonu
def verify_polar_license(license_key: str) -> bool:
    if not license_key:
        return False
    org_id = st.secrets.get("POLAR_ORG_ID", "")
    if not org_id:
        return False
    try:
        response = requests.post(
            "https://polar.sh",
            json={"key": license_key.strip(), "organization_id": org_id},
            timeout=10
        )
        return response.json().get("status") == "granted"
    except Exception:
        return False

# Tek Tıkla Demo için Bellekte 3 Gerçekçi PDF Üretici
def generate_sample_pdfs():
    samples = [
        ("Alpha_Logistics_Quote.pdf", "ALPHA GLOBAL LOGISTICS INC.\nQuote ID: QT-9941 | Date: 2026-12-27\n1. Industrial Barcode Scanner Pro X200 | SKU: SCN-200 | Qty: 15 | Unit: 145.00 USD | VAT: 10% | Total: 2392.50 USD | Warranty: 2 Years\n2. Thermal Label Printer ZT411 | SKU: PRT-411 | Qty: 4 | Unit: 820.00 USD | VAT: 10% | Total: 3608.00 USD | Warranty: 3 Years\nDelivery: 5 business days | Payment Terms: Net 30 days"),
        ("Beta_Hardware_GmbH_Offer.pdf", "BETA SUPPLY & HARDWARE GMBH (Berlin)\nOffer Ref: B88-2026\n- Rugged Handheld Scanner X200 (Code: BX-200) | 15 pcs @ 132.50 EUR + 19% VAT = 2365.13 EUR | Warranty: 24 Months\n- Heavy Duty Thermal Printer ZT411 (Code: BP-411) | 4 pcs @ 790.00 EUR + 19% VAT = 3760.40 EUR | Warranty: 24 Months\nDelivery: 2 weeks (EXW Berlin) | Payment Terms: 50% upfront, 50% delivery"),
        ("Gamma_Warehouse_Proposal.pdf", "GAMMA OFFICE & WAREHOUSE SOLUTIONS\nProposal #402-G\n* Wireless Barcode Scanner X200 (Item #GW200) - 15 units x $138.00 (0% Tax) = $2070.00 | Warranty: 1 Year\n* Industrial Thermal Printer ZT411 (Item #GW411) - 4 units x $850.00 (0% Tax) = $3400.00 | Warranty: 1 Year\nDelivery: In stock, ships in 48 hours | Payment Terms: Due upon receipt")
    ]
    generated = []
    for filename, content in samples:
        pdf = FPDF()
        pdf.add_page()
        pdf.set_font("Helvetica", size=11)
        pdf.multi_cell(0, 8, content)
        buf = io.BytesIO(pdf.output())
        buf.name = filename
        generated.append(buf)
    return generated

# Yapay Zeka Veri Şeması (Dinamik Özel Alanlar Dahil)
class CustomAttribute(BaseModel):
    field_name: str = Field(description="Name of the requested custom attribute")
    field_value: str = Field(description="Extracted value from the PDF, or 'Not specified'")

class QuoteItem(BaseModel):
    vendor_name: str = Field(description="Name of the supplier or vendor company")
    item_description: str = Field(description="Description of the quoted product or service")
    quantity: float = Field(description="Item quantity (default to 1 if not specified)")
    unit_price: float = Field(description="Unit price excluding tax/VAT")
    currency: str = Field(description="Currency code such as USD, EUR, GBP, TRY")
    tax_rate: str = Field(description="Tax or VAT rate (e.g., 20%, 0%, or 'Not specified')")
    total_amount: float = Field(description="Total amount including tax/VAT")
    normalized_total_usd: float = Field(description="Convert total_amount to approximate USD using standard market rates")
    delivery_time: str = Field(description="Lead time or delivery date (default to 'Not specified')")
    payment_terms: str = Field(description="Payment terms or net days (default to 'Not specified')")
    custom_attributes: list[CustomAttribute] = Field(default_factory=list, description="Values for any extra user-requested columns")

class QuoteList(BaseModel):
    items: list[QuoteItem]

def analyze_pdf_with_retry(client, pdf_bytes, prompt, max_retries=3):
    models_to_try = ["gemini-3.5-flash-lite", "gemini-2.5-flash"]
    last_error = None
    for model_name in models_to_try:
        for attempt in range(max_retries):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=[
                        types.Part.from_bytes(data=pdf_bytes, mime_type="application/pdf"),
                        prompt
                    ],
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=QuoteList,
                        temperature=0.1,
                    ),
                )
                return QuoteList.model_validate_json(response.text)
            except Exception as e:
                last_error = e
                if "503" in str(e) or "429" in str(e):
                    time.sleep(2 * (attempt + 1))
                    continue
                break
    raise last_error

# --- YAN MENÜ (PLAN & LİSANS YÖNETİMİ) ---
with st.sidebar:
    st.header("💎 Plan & Access")
    if st.session_state.is_pro:
        st.success("✅ **Pro Plan Active** (Unlimited Quotes)")
    else:
        st.info(f"🎁 **Free Trial:** {st.session_state.free_uses_left} PDF extractions left")
        st.markdown("### Upgrade to Pro ($19/mo)")
        st.markdown("- **Unlimited** PDF quote extractions\n- **Custom columns** (SKU, Warranty, etc.)\n- **Multi-currency** USD normalization\n- **Executive Excel** comparison reports")
        checkout_url = st.secrets.get("POLAR_CHECKOUT_URL", "https://polar.sh")
        st.link_button("💳 Get Pro License Key ($19/mo)", checkout_url, type="primary", use_container_width=True)
        
        st.divider()
        license_input = st.text_input("Have a License Key? Paste here:", type="password")
        if st.button("Activate License", use_container_width=True):
            if verify_polar_license(license_input):
                st.session_state.is_pro = True
                st.rerun()
            else:
                st.error("Invalid or inactive license key.")

    st.divider()
    st.caption("🔒 **Privacy First:** Files are processed in-memory and never stored on our servers.")

# --- ANA EKRAN BAŞLIĞI ---
st.markdown('<div class="main-header">📊 QuoteSync AI</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Turn messy supplier PDF quotes & invoices into a standardized, multi-currency Excel comparison table in seconds.</div>', unsafe_allow_html=True)

st.markdown('<div class="trust-badge">🛡️ <b>Zero-Retention Security:</b> Your pricing documents are encrypted in transit, processed strictly in memory, and immediately discarded.</div>', unsafe_allow_html=True)

# --- ADIM 1: ÖZEL SÜTUN SEÇİMİ & HEDEF PARA BİRİMİ ---
with st.expander("⚙️ Customize Output Columns (Optional — Add SKU, Warranty, Discount, etc.)", expanded=True):
    col_c1, col_c2 = st.columns([3, 1])
    with col_c1:
        custom_cols_input = st.text_input(
            "Extra Columns to Extract (comma-separated):",
            value="SKU / Part Number, Warranty Period",
            help="Type any specific fields from your industry (e.g. Discount Rate, Incoterms, Weight, Brand) separated by commas."
        )
    with col_c2:
        st.selectbox("Comparison Currency:", ["USD ($)", "EUR (€) - Pro", "GBP (£) - Pro"], index=0)

custom_fields_list = [c.strip() for c in custom_cols_input.split(",") if c.strip()]

# --- ADIM 2: DOSYA YÜKLEME VEYA TEK TIKLA DEMO ---
col_up, col_demo = st.columns([3, 1])
with col_up:
    uploaded_files = st.file_uploader(
        "Upload Supplier PDF Quotes or Invoices",
        type=["pdf"],
        accept_multiple_files=True
    )
with col_demo:
    st.write("")
    st.write("")
    if st.button("🧪 Load 3 Sample Quotes", help="No PDFs handy? Click to load 3 realistic vendor quotes (USD & EUR) for instant testing.", use_container_width=True):
        st.session_state.demo_files = generate_sample_pdfs()
        st.toast("✅ 3 sample vendor quotes loaded! Click 'Extract & Compare Quotes' below.")

active_files = uploaded_files if uploaded_files else st.session_state.demo_files

if active_files and not uploaded_files:
    st.info(f"📂 **Demo Mode Active:** {len(active_files)} sample quotes ready (`Alpha_Logistics_Quote.pdf`, `Beta_Hardware_GmbH_Offer.pdf`, `Gamma_Warehouse_Proposal.pdf`).")

# --- ADIM 3: ANALİZ VE ÇIKTI ---
api_key = st.secrets.get("GEMINI_API_KEY", "")

if st.button("🚀 Extract & Compare Quotes", type="primary", use_container_width=True):
    if not api_key:
        st.error("Server configuration error: GEMINI_API_KEY missing in secrets.")
    elif not active_files:
        st.warning("Please upload at least one PDF file or click 'Load 3 Sample Quotes'.")
    elif not st.session_state.is_pro and st.session_state.free_uses_left < len(active_files):
        st.error(f"Free trial limit reached! You have {st.session_state.free_uses_left} free file(s) left, but selected {len(active_files)}. Upgrade to Pro in the sidebar for unlimited access.")
    else:
        client = genai.Client(api_key=api_key)
        all_items = []
       
        progress_bar = st.progress(0)
        for index, file in enumerate(active_files):
            with st.spinner(f"📄 Analyzing '{file.name}' with AI..."):
                file.seek(0)
                pdf_bytes = file.read()
                
                custom_instruction = ""
                if custom_fields_list:
                    custom_instruction = f"Also extract these specific custom attributes for each line item into 'custom_attributes': {', '.join(custom_fields_list)}."
                
                prompt = f"""
                This PDF document is a vendor price quote, proposal, or invoice.
                Extract all line items (products or services) and standardize them according to the requested schema.
                Convert total_amount into normalized_total_usd accurately so quotes in different currencies can be compared.
                {custom_instruction}
                Return numeric values strictly as numbers.
                """
                try:
                    result = analyze_pdf_with_retry(client, pdf_bytes, prompt)
                    for item in result.items:
                        row = {
                            "Vendor Name": item.vendor_name,
                            "Item / Service": item.item_description,
                            "Quantity": item.quantity,
                            "Unit Price": item.unit_price,
                            "Currency": item.currency,
                            "Tax Rate": item.tax_rate,
                            "Total Amount": item.total_amount,
                            "Est. Total (USD)": item.normalized_total_usd,
                            "Delivery Time": item.delivery_time,
                            "Payment Terms": item.payment_terms,
                        }
                        extracted_custom = {ca.field_name.lower(): ca.field_value for ca in item.custom_attributes}
                        for cf in custom_fields_list:
                            row[cf] = extracted_custom.get(cf.lower(), "Not specified")
                            
                        row["Source File"] = file.name
                        all_items.append(row)
                        
                    if not st.session_state.is_pro:
                        st.session_state.free_uses_left -= 1
                except Exception as e:
                    st.error(f"Could not process '{file.name}': {e}")
            
            progress_bar.progress((index + 1) / len(active_files))

        if all_items:
            df = pd.DataFrame(all_items)
            
            vendor_summary = df.groupby("Vendor Name", as_index=False).agg({
                "Est. Total (USD)": "sum",
                "Delivery Time": "first",
                "Payment Terms": "first"
            }).sort_values(by="Est. Total (USD)")
            
            best_vendor = vendor_summary.iloc[0]["Vendor Name"]
            lowest_price = vendor_summary.iloc[0]["Est. Total (USD)"]
            highest_price = vendor_summary.iloc[-1]["Est. Total (USD)"]
            savings = highest_price - lowest_price

            st.success("✅ All quotes successfully extracted, normalized, and compared!")
            
            col1, col2, col3 = st.columns(3)
            col1.metric("🏆 Best Offer (Lowest Cost)", best_vendor)
            col2.metric("💰 Lowest Total (USD)", f"${lowest_price:,.2f}")
            col3.metric("📉 Potential Savings", f"${savings:,.2f}")

            st.subheader("📋 Vendor Summary Comparison")
            st.dataframe(vendor_summary, use_container_width=True, hide_index=True)

            st.subheader("🔍 Detailed Line-by-Line Breakdown")
            st.dataframe(df, use_container_width=True, hide_index=True)
            
            excel_buffer = io.BytesIO()
            with pd.ExcelWriter(excel_buffer, engine="openpyxl") as writer:
                vendor_summary.to_excel(writer, index=False, sheet_name="Executive Summary")
                df.to_excel(writer, index=False, sheet_name="Line Items Detail")
            
            st.download_button(
                label="📥 Download Multi-Sheet Excel Report (.xlsx)",
                data=excel_buffer.getvalue(),
                file_name="QuoteSync_Comparison_Report.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True
            )
