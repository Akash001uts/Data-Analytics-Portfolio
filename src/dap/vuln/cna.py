"""One name per CVE Numbering Authority (CNA).

v4 records name the assigner by email (`secure@microsoft.com`), v5 records by short name
(`microsoft`). Without this, every CNA that published in both eras is counted twice.
"""

import re

import pandas as pd

# v4 emails whose v5 short name isn't just the email's domain. Checked against the v5 names
# in the build (each target appears as a v5 `assigner`).
EMAIL_TO_SHORT = {
    "cve@mitre.org": "mitre",
    "security-advisories@github.com": "github_m",
    "security@android.com": "google_android",
    "chrome-cve-admin@google.com": "chrome",
    "talos-cna@cisco.com": "talos",
    "zdi-disclosures@trendmicro.com": "zdi",
    "psirt@us.ibm.com": "ibm",
    "secalert_us@oracle.com": "oracle",
    "security@huntr.dev": "@huntr_ai",
    "ics-cert@hq.dhs.gov": "icscert",
    "jenkinsci-cert@googlegroups.com": "jenkins",
    "vultures@jpcert.or.jp": "jpcert",
    "mobile.security@samsung.com": "samsungmobile",
    "support@hackerone.com": "hackerone",
    "cve@cert.org.tw": "twcert",
    "vulnreport@tenable.com": "tenable",
    "psirt@paloaltonetworks.com": "palo_alto",
    "security@progress.com": "progresssoftware",
    "cert@cert.org": "certcc",
    "security-alert@hpe.com": "hpe",
    "hp-security-alert@hp.com": "hp",
    "twcert@cert.org.tw": "twcert",
    "cybersecurity@schneider-electric.com": "schneider",
    "cybersecurity@se.com": "schneider",
    "info@cert.vde.com": "certvde",
    "security@ubuntu.com": "canonical",
    "cna@cyber.gov.il": "incd",
    "vulnerabilities@zephyrproject.org": "zephyr",
    "help@fluidattacks.com": "fluid attacks",
    "security@golang.org": "go",
    "cybersecurity@hitachienergy.com": "hitachi energy",
    "product-cna@github.com": "github_p",
    "psirt@wdc.com": "wdc psirt",
    "cybersecurity@dahuatech.com": "dahua",
    "mitsubishielectric.psirt@yd.mitsubishielectric.co.jp": "mitsubishi",
    "psirt@sick.de": "sick ag",
    "responsible-disclosure@pingidentity.com": "ping identity",
    "security@craftersoftware.com": "crafter",
    "cve_disclosure@tech.gov.sg": "govtech csg",
}
# Company renames (McAfee to Trellix, Micro Focus to OpenText) are left as separate CNAs.

# Second-level domains that aren't the organisation's name (e.g. `x@foo.co.uk`)
_GENERIC = {"co", "com", "or", "org", "net", "ac", "gov", "go", "ne", "edu"}


def normalise_cna(assigner: str | None) -> str | None:
    """Map a v4 email or a v5 short name to the v5 short name, lower case."""
    if assigner is None or (isinstance(assigner, float) and pd.isna(assigner)):
        return None
    a = str(assigner).strip().lower()
    if not a:
        return None
    if a in EMAIL_TO_SHORT:
        return EMAIL_TO_SHORT[a]
    if "@" in a and not a.startswith("@"):
        # psirt@us.ibm.com -> ibm, vultures@jpcert.or.jp -> jpcert: drop the top-level domain,
        # then any generic label left at the end, and keep the last one
        labels = [p for p in a.split("@", 1)[1].split(".") if p][:-1]
        while len(labels) > 1 and labels[-1] in _GENERIC:
            labels.pop()
        return re.sub(r"[^a-z0-9_-]", "", labels[-1]) if labels else a
    return a


def normalise(series: pd.Series) -> pd.Series:
    mapping = {a: normalise_cna(a) for a in series.dropna().unique()}
    return series.map(mapping)
