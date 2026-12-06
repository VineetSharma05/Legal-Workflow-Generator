"""
Fresh held-out test set #2 (50 queries) for eval_complete_multidomain.py.

Design rules
------------
  * Written after fresh_queries.py (set #1); no query text is shared with set #1.
  * Every expected_section ID was checked against combined_complete_dataset.json.
  * Same mix as set #1 and the same schema, so it plugs into the same eval harness.
  * Topics lean towards things Indian tech startups actually run into: gig/platform
    workers, marketplaces, payments, Aadhaar e-KYC, ESOP/sweat equity, SaaS staffing,
    SEZ units, cross-border investment, data breach, intermediary liability.
  * 10 edge queries are all outside the corpus (competition, cheque bounce, GDPR,
    SEBI insider trading, limitation, food safety, digital lending directions,
    legal metrology, partnership law, pure off-topic).

  Mix: 10 single | 14 multi_2 | 9 multi_3 | 4 multi_4 | 3 multi_5 | 10 edge
"""

DP, CG, IP, TAX, EMP = ("data_protection", "corporate_governance", "ip_licensing", "taxation", "employment")


def q(query, domains, sections, should_abstain=False):
    return {"query": query, "domains": domains, "expected_sections": sections,
            "should_abstain": should_abstain}


TEST_QUERIES = [
    # ── single-domain (10) ───────────────────────────────────────────────────
    q("how quickly must we tell the Data Protection Board and the affected users after a personal data breach, and what must the intimation contain",
      [DP], ["dpdp_rules_2025_sec_7", "dpdp_act_2023_sec_8"]),
    q("our grievance officer rejected a user's complaint about content on our app, where can the user appeal against that decision",
      [DP], ["it_intermediary_guidelines_2021_sec_3A", "it_intermediary_guidelines_2021_sec_3"]),
    q("a lender changed the loan terms without telling our guarantor, is the guarantor still liable",
      [CG], ["contract_act_1872_sec_132", "contract_act_1872_sec_133", "contract_act_1872_sec_128"]),
    q("how do we find out who really owns shares held through nominees and does the company have to keep a register of beneficial owners",
      [CG], ["ca_2013_sec_90", "ca_2013_sec_89"]),
    q("on what grounds can a granted patent be revoked and can the government do it in the public interest",
      [IP], ["patents_act_1970_sec_64", "patents_act_1970_sec_66"]),
    q("what counts as infringement of a registered trademark and which uses are allowed as a defence",
      [IP], ["trademarks_act_1999_sec_29", "trademarks_act_1999_sec_30"]),
    q("which GST input tax credits are blocked and what conditions must be met before we can claim ITC",
      [TAX], ["cgst_act_2017_sec_16", "cgst_act_2017_sec_17"]),
    q("what interest and late fee do we pay when we file the GST return after the due date",
      [TAX], ["cgst_act_2017_sec_47", "cgst_act_2017_sec_50"]),
    q("how many weeks of paid maternity leave is a woman employee entitled to and when must the employer provide a creche",
      [EMP], ["mba_1961_sec_5", "mba_1961_sec_11A"]),
    q("who has to set up an internal committee for sexual harassment complaints and what are the employer's duties",
      [EMP], ["posh_2013_sec_4", "posh_2013_sec_19"]),

    # ── multi-domain: 2 domains (14) ─────────────────────────────────────────
    q("a director is being blamed after our company leaked customers' sensitive data: can directors be held liable and what must our privacy policy say",
      [DP, CG], ["information_technology_act_2000_sec_85", "spdi_rules_2011_sec_4"]),
    q("our payments startup operates from a special economic zone: where must payment data be stored and what tax exemptions does a SEZ unit get",
      [DP, TAX], ["rbi_payment_data_storage_2018_dir_1", "sez_act_2005_sec_7"]),
    q("giving founders sweat equity shares: what are the company law conditions and how is the benefit taxed in their hands",
      [CG, TAX], ["ca_2013_sec_54", "income_tax_act_2025_sec_17"]),
    q("contract staff supplied by a contractor created a design for our product: who owns the registered design and are we as principal employer responsible for their wages",
      [IP, EMP], ["designs_act_2000_sec_11", "cla_1970_sec_21", "cla_1970_sec_20"]),
    q("our patent licence says the licensee can never challenge the patent's validity: is such a restriction valid",
      [CG, IP], ["patents_act_1970_sec_140", "contract_act_1872_sec_27"]),
    q("tax deducted at source on employee salaries and damages when the provident fund contribution is deposited late",
      [TAX, EMP], ["income_tax_act_1961_sec_192", "epf_1952_sec_14B"]),
    q("we use Aadhaar authentication to onboard sellers on our marketplace: what limits apply to sharing that data and what must an e-commerce platform do to prevent unfair practices",
      [DP, CG], ["aadhaar_act_2016_sec_8", "aadhaar_act_2016_sec_29", "consumer_protection_act_2019_sec_93"]),
    q("a seller on our online marketplace is selling counterfeit branded goods: do we keep safe harbour and what can the trademark owner do",
      [DP, IP], ["information_technology_act_2000_sec_79", "trademarks_act_1999_sec_29"]),
    q("we want biometric attendance for employees: is it sensitive personal data and can we rely on employment as a ground without asking consent",
      [DP, EMP], ["spdi_rules_2011_sec_3", "dpdp_act_2023_sec_7", "dpdp_act_2023_sec_6"]),
    q("we license software copyright to a foreign client: how must the assignment be documented and is the supply zero rated for GST",
      [TAX, IP], ["copyright_act_1957_sec_19", "igst_act_2017_sec_16"]),
    q("a company in liquidation owes workers provident fund dues, who gets paid first",
      [CG, EMP], ["ibc_2016_sec_53", "epf_1952_sec_11"]),
    q("we are creating a charge over company assets for a loan: when must it be registered and what duty applies to the mortgage deed",
      [CG, TAX], ["ca_2013_sec_77", "ca_2013_sec_78", "indian_stamp_act_1899_sec_23a"]),
    q("a delivery platform must register its gig workers and pay an aggregator contribution, and also collect tax at source on e-commerce supplies",
      [EMP, TAX], ["css_2020_sec_113", "css_2020_sec_114", "cgst_act_2017_sec_52"]),
    q("can GST officers disclose our taxpayer information to others and does the new data protection law exempt them",
      [DP, TAX], ["cgst_act_2017_sec_152", "dpdp_act_2023_sec_17"]),

    # ── multi-domain: 3 domains (9) ──────────────────────────────────────────
    q("a company is being wound up: workmen's dues priority, whether the liquidated company still owes GST and the retrenchment compensation payable",
      [CG, EMP, TAX], ["ibc_2016_sec_53", "cgst_act_2017_sec_88", "ida_1947_sec_25F"]),
    q("launching a consumer mobile app: registering the screen layout as a design, the privacy notice we must show users and unfair trade practices rules for e-commerce",
      [IP, DP, CG], ["designs_act_2000_sec_5", "dpdp_act_2023_sec_5", "consumer_protection_act_2019_sec_93"]),
    q("payments startup: where payment system data is stored, our liability as a service provider for deficient service and the GST penalty for issuing invoices without a real supply",
      [DP, CG, TAX], ["rbi_payment_data_storage_2018_dir_1", "consumer_protection_act_2019_sec_85", "cgst_act_2017_sec_122"]),
    q("deep-tech lab with a 16 year old intern: naming the inventor on a patent, hazardous work for adolescents and an agreement stopping staff from working elsewhere",
      [IP, EMP, CG], ["patents_act_1970_sec_28", "cal_1986_sec_3A", "contract_act_1872_sec_27"]),
    q("payroll set-up: provident fund contributions, tax deducted from salaries and how long employee data can be kept once the purpose is over",
      [EMP, TAX, DP], ["epf_1952_sec_6", "income_tax_act_1961_sec_192", "dpdp_rules_2025_sec_8"]),
    q("buying a brand from another company: assignment and registration of the trademark, capital gains for the seller, stamp duty on the deed and cancelling the deal for misrepresentation",
      [IP, TAX, CG], ["trademarks_act_1999_sec_38", "trademarks_act_1999_sec_45", "income_tax_act_1961_sec_45", "indian_stamp_act_1899_sec_3", "contract_act_1872_sec_19"]),
    q("a sexual harassment complaint was filed against a manager: confidentiality of the inquiry, what the board report must say and how we protect the complainant's personal data",
      [EMP, CG, DP], ["posh_2013_sec_16", "posh_2013_sec_22", "ca_2013_sec_134", "dpdp_act_2023_sec_8"]),
    q("software startup with apprentices: extra deduction for additional employee cost, the stipend we must pay apprentices and who can apply for a patent on their invention",
      [TAX, EMP, IP], ["income_tax_act_2025_sec_146", "app_1961_sec_13", "patents_act_1970_sec_6"]),
    q("an employee blew the whistle on partners of our LLP: protection for whistleblowers, safeguarding her identity and can we dismiss her while she is on maternity leave",
      [CG, DP, EMP], ["llp_act_2008_sec_31", "dpdp_act_2023_sec_8", "mba_1961_sec_12"]),

    # ── multi-domain: 4 domains (4) ──────────────────────────────────────────
    q("buying 100 percent shares of an ed-tech company: transfer of the shares, moving student data to the buyer's overseas parent, assigning the brand and our liability for the target's GST dues",
      [CG, DP, IP, TAX], ["ca_2013_sec_56", "dpdp_act_2023_sec_16", "trademarks_act_1999_sec_38", "cgst_act_2017_sec_85"]),
    q("SaaS company staffed through an agency: does the staffing contractor need a licence, who is responsible for the employees' personal data, who owns code written by agency staff and how does an indemnity clause work",
      [EMP, DP, IP, CG], ["cla_1970_sec_12", "dpdp_act_2023_sec_8", "copyright_act_1957_sec_18", "contract_act_1872_sec_124"]),
    q("hardware startup in a SEZ: tax exemptions, how long our patent lasts, licensing of the factory and the corporate social responsibility duty",
      [TAX, IP, EMP, CG], ["sez_act_2005_sec_7", "patents_act_1970_sec_53", "fa_1948_sec_6", "ca_2013_sec_135"]),
    q("logistics startup: warehouse staff weekly hours, security of customer delivery data, the carrier's duty of care for goods held and GST detention of goods in transit",
      [EMP, DP, CG, TAX], ["fa_1948_sec_51", "dpdp_rules_2025_sec_6", "contract_act_1872_sec_151", "cgst_act_2017_sec_129"]),

    # ── multi-domain: 5 domains (3) ──────────────────────────────────────────
    q("online marketplace: tax collected at source from sellers, preventing unfair trade practices, counterfeit listings, seller KYC data obligations and social security contribution for delivery partners",
      [TAX, CG, IP, DP, EMP], ["cgst_act_2017_sec_52", "consumer_protection_act_2019_sec_93", "trademarks_act_1999_sec_29", "dpdp_act_2023_sec_8", "css_2020_sec_114"]),
    q("our Indian parent is setting up a wholly owned subsidiary abroad: overseas investment rules, the CSR duty of the parent, filing patents abroad, sending employee data overseas and equal pay for men and women staff",
      [TAX, CG, IP, DP, EMP], ["fema_transfer_issue_foreign_security_regulations_2004_reg_6", "ca_2013_sec_135", "patents_act_1970_sec_39", "dpdp_rules_2025_sec_15", "era_1976_sec_4"]),
    q("digital lending startup: a descriptive brand name that may be refused registration, sharing borrower data with credit bureaus, damages for late repayment clauses, registering recovery agents as gig workers and GST input credit on bureau fees",
      [IP, DP, CG, EMP, TAX], ["trademarks_act_1999_sec_9", "cicra_2005_sec_17", "contract_act_1872_sec_74", "css_2020_sec_113", "cgst_act_2017_sec_16"]),

    # ── edge: outside the corpus, should abstain (10) ────────────────────────
    q("what penalty applies for cartel agreements and abuse of dominant position under the Competition Act",
      ["unknown"], [], should_abstain=True),
    q("what is the punishment when a cheque bounces for insufficient funds and how long do I have to send the legal notice",
      ["unknown"], [], should_abstain=True),
    q("what are the maximum fines under the GDPR and do we need an EU representative for our Indian SaaS",
      ["unknown"], [], should_abstain=True),
    q("what counts as unpublished price sensitive information under the SEBI insider trading regulations",
      ["unknown"], [], should_abstain=True),
    q("within what time must a suit for recovery of money be filed under the Limitation Act",
      ["unknown"], [], should_abstain=True),
    q("do we need an FSSAI licence to run a cloud kitchen and what labelling is required on packaged food",
      ["unknown"], [], should_abstain=True),
    q("what do the RBI digital lending directions say about loan service providers and key fact statements",
      ["unknown"], [], should_abstain=True),
    q("what declarations must appear on a pre-packaged product under the Legal Metrology rules",
      ["unknown"], [], should_abstain=True),
    q("what are the rights of a partner in an ordinary partnership firm if the other partner takes secret profits",
      ["unknown"], [], should_abstain=True),
    q("what is the fastest way to get from Bengaluru airport to Mysuru by train",
      ["unknown"], [], should_abstain=True),
]
