"""Generate realistic multi-page sample PDF documents for testing KnowledgeAI."""

from pathlib import Path
from fpdf import FPDF


def create_company_handbook(output_path: Path) -> None:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)

    # Page 1
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "Acme Cloud Corp - Employee Handbook 2026", ln=True)
    pdf.ln(4)
    pdf.set_font("Helvetica", "", 11)
    pdf.multi_cell(
        0,
        7,
        "1. Working Hours & Remote Work Policy\n"
        "Acme Cloud Corp operates on a hybrid schedule. Core collaboration hours are "
        "10:00 AM to 3:00 PM local time, Monday through Friday. Full-time employees "
        "are eligible for up to 3 remote workdays per week after completing their 90-day "
        "onboarding period.\n\n"
        "2. Paid Time Off (PTO) & Holidays\n"
        "All full-time employees receive 22 days of Paid Time Off (PTO) per calendar year, "
        "accrued monthly, plus 12 paid company holidays. Unused PTO up to 5 days may be "
        "carried over into the next calendar year.",
    )

    # Page 2
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(0, 10, "3. Expense Reimbursement & Learning Budget", ln=True)
    pdf.ln(2)
    pdf.set_font("Helvetica", "", 11)
    pdf.multi_cell(
        0,
        7,
        "Each employee is granted an annual Learning & Development stipend of $1,500 "
        "for conferences, certifications, and technical books. Home office equipment "
        "reimbursements up to $800 are available during the first year of employment.\n\n"
        "4. Security & Data Handling\n"
        "Employees must use hardware security keys for production access and never store "
        "API keys or customer data in unencrypted local files.",
    )
    pdf.output(str(output_path))


def create_product_architecture(output_path: Path) -> None:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)

    # Page 1
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "NovaSearch Engine - Technical Architecture", ln=True)
    pdf.ln(4)
    pdf.set_font("Helvetica", "", 11)
    pdf.multi_cell(
        0,
        7,
        "1. Overview\n"
        "NovaSearch is a distributed vector search engine built on top of FastAPI and "
        "ChromaDB. It supports hybrid dense-vector and keyword retrieval with sub-50ms "
        "p95 query latency for collections up to 10 million documents.\n\n"
        "2. Embedding Pipeline\n"
        "Documents are split into 1000-character chunks with a 200-character overlap "
        "and embedded using the all-MiniLM-L6-v2 sentence transformer model.",
    )

    # Page 2
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(0, 10, "3. API Rate Limits & Authentication", ln=True)
    pdf.ln(2)
    pdf.set_font("Helvetica", "", 11)
    pdf.multi_cell(
        0,
        7,
        "All NovaSearch API endpoints require a Bearer token in the Authorization header. "
        "Standard tier accounts are limited to 120 requests per minute, while Enterprise "
        "tier accounts support up to 2,000 requests per minute with dedicated SLA.",
    )
    pdf.output(str(output_path))


if __name__ == "__main__":
    samples_dir = Path(__file__).resolve().parent
    create_company_handbook(samples_dir / "company_handbook.pdf")
    create_product_architecture(samples_dir / "product_architecture.pdf")
    print("Sample PDFs generated successfully.")
