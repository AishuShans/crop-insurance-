import io
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader

def generate_claim_pdf(claim) -> bytes:
    buffer = io.BytesIO()
    p = canvas.Canvas(buffer, pagesize=letter)
    width, height = letter
    
    # Title
    p.setFont("Helvetica-Bold", 16)
    p.drawString(50, height - 50, f"Crop Insurance Claim Report: {claim.claim_id}")
    
    # Farmer Details
    p.setFont("Helvetica", 12)
    p.drawString(50, height - 80, f"Farmer Name: {claim.farmer_name}")
    p.drawString(50, height - 100, f"Phone Number: {claim.phone_number}")
    p.drawString(50, height - 120, f"Village: {claim.village}")
    
    # Claim Details
    p.drawString(50, height - 150, f"Crop Type: {claim.crop_type}")
    p.drawString(50, height - 170, f"Event Type: {claim.event_type}")
    p.drawString(50, height - 190, f"Event Dates: {claim.event_start_date} to {claim.event_end_date}")
    
    # Analysis Results
    p.setFont("Helvetica-Bold", 14)
    p.drawString(50, height - 230, "NDVI & Damage Analysis")
    
    p.setFont("Helvetica", 12)
    p.drawString(50, height - 250, f"Damage Percentage: {claim.damage_percentage}%")
    p.drawString(50, height - 270, f"ML Prediction: {claim.ml_prediction}")
    p.drawString(50, height - 290, f"Final Status: {claim.status}")
    if claim.admin_notes:
        p.drawString(50, height - 310, f"Admin Notes: {claim.admin_notes}")
        
    p.showPage()
    p.save()
    
    buffer.seek(0)
    return buffer.read()
