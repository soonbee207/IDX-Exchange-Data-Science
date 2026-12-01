# Week 1 — Key column notes

**Goal:** Predict `ClosePrice` (final sale price) for a California single-family home from characteristics that would be known at query time.

**Required filter:** `PropertyType = Residential` and `PropertySubType = SingleFamilyResidence`.

**Source:** CRMLS sold history accessed through IDX / Trestle. Field definitions come from `Trestle Property MetaData.pdf` (RESO/Trestle names).

**Local data (not in this repo):**

`<local-private-data-directory>/CRMLSSold`

Access is confirmed. Monthly `CRMLSSold*.csv` files are present for 2024-01 through 2026-04 (28 months). The internship prompt requires a minimum of 6 months. Week 2 uses the six most recent complete months (2025-11 through 2026-04). Those six files load successfully: 122,756 sold rows, of which 60,695 are Residential / SingleFamilyResidence.

Use **sold files only**. `CRMLSListing` files are on-market listings, often have empty `ClosePrice`, and are not the training set for this task.

## Key columns

| Column | Meaning | How it will be used |
|---|---|---|
| `ClosePrice` | Final recorded sale price | **Target.** Never impute. Drop nulls and non-positive values. |
| `CloseDate` | Date the sale closed | Chronological split in Week 3. In EDA, check date coverage. |
| `PropertyType` | Broad property class (e.g. Residential) | Filter to `Residential`. |
| `PropertySubType` | Finer class (e.g. SingleFamilyResidence, Condominium) | Filter to `SingleFamilyResidence`. |
| `LivingArea` | Interior living area in square feet | Core size feature. Watch zeros, missing values, and extreme outliers. |
| `BedroomsTotal` | Bedroom count | This extract's bedroom field (there is no `Bedrooms` column). |
| `BathroomsTotalInteger` | Whole-number bathroom count | This extract's bathroom field (there is no `Bathrooms` column). |
| `LotSizeSquareFeet` | Lot size in square feet | Preferred lot-size field. |
| `LotSizeAcres` | Lot size in acres | Cross-check only. |
| `LotSizeArea` | Lot size in the listed unit | Cross-check only. |
| `YearBuilt` | Year the property was built | Later: age at sale = sale year − year built. |
| `City` | City name | Location feature / grouping. |
| `PostalCode` | ZIP code | Location feature / grouping. |
| `CountyOrParish` | County | Location feature / grouping. |
| `StateOrProvince` | State | Sanity check that records are California. |
| `Latitude`, `Longitude` | Property coordinates | Later spatial / school-district features. |
| `ListingKey`, `ListingId` | Unique listing identifiers | Deduping only. Not a model feature. |
| `MlsStatus` | Listing status | Sold files should be `Closed`. |
| `ListPrice` | Asking price at close | Inspect only. **Do not use as a feature.** |
| `OriginalListPrice` | First asking price | Inspect only. **Do not use as a feature.** |
| `DaysOnMarket` | Days the listing was on market | Inspect only. **Do not use as a feature.** |

`ListPrice`, `OriginalListPrice`, and `DaysOnMarket` encode market outcome information that would not be known in the same way for an off-market valuation. The internship best-practices note treats them as leakage. They stay out of the model.

## File-format quirk

Some months are named `CRMLSSoldYYYYMM.csv` and others `CRMLSSoldYYYYMM_filled.csv`. The filled files add `latfilled` / `lonfilled` and drop a couple of agent-AOR columns. Load by **column name**, not position.

## Environment

Week 1 environment check:

- Git: this repository
- Python packages: see `requirements.txt` (`pandas`, `matplotlib`, `jupyter`)
- Notebook: `notebooks/01_exploration.ipynb`
