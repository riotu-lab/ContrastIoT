# Representative explanations (full LLM text)

## Case A: CICIDS2017, test flow #399579, true class DoS Slowloris

- LLM label: DoS Slowloris; neighbour support 3/3; c_llm = 0.95 (accepted)
- Final label: DoS Slowloris (L2), correct; RAGAS faithfulness 0.857

> The flow features show a high Flow Duration of 1.3135 and a low number of packets in both directions (Total Fwd Packets: 0.0121, Total Bwd packets: -0.1096). These characteristics are consistent with the DoS Slowloris attack, which is known for prolonged connection times and limited packet exchange.

## Case B: RT-IoT22, test flow #925, true class DOS_SYN_Hping

- LLM label: DOS_SYN_Hping; neighbour support 4/4; c_llm = 0.95 (accepted)
- Final label: DOS_SYN_Hping (L2), correct; RAGAS faithfulness 0.857

> The flow features show a high SYN Flag Count of 0.2147 and a low fwd_pkts_tot value of -0.3407. These indicators suggest a Denial-of-Service (DoS) attack using the SYN Flood technique, specifically the Hping tool (DOS_SYN_Hping). The high SYN Flag Count indicates a large number of SYN packets being sent, which is characteristic of a SYN Flood attack. The low fwd_pkts_tot value suggests that not many data packets are being transmitted after the initial SYN packets, further supporting the SYN Flood hypothesis.

## Case C: WUSTL-EHMS-2020, test flow #610, true class Data Alteration

- LLM label: Data Alteration; neighbour support 3/3; c_llm = 0.95 (accepted)
- Final label: Data Alteration (L2), correct; RAGAS faithfulness 0.667

> The 'SrcBytes' feature with a value of 36.928001403808594 is significantly higher than normal, indicating an increased amount of data sent from the source which could be indicative of data alteration. Additionally, the presence of 'Data Alteration' in the retrieved neighbor labels supports this conclusion.

## Case D: CICIDS2017, test flow #92295, true class DoS Slowhttptest

- LLM label: DoS Slowhttptest; neighbour support 4/5 (DoS Hulk x1); c_llm = 0.76 (accepted)
- Final label: DoS Slowhttptest (L2), correct; RAGAS faithfulness 0.000

> The flow features show a long Flow Duration (-1.4448) and high Fwd Packets/s (1.4463), which are indicative of a Denial of Service (DoS) attack, specifically the Slowhttptest type. Additionally, the Total Length of Forward Packet (0.6724) is relatively low compared to the Backward packet length, suggesting a slow and steady request pattern characteristic of the Slowhttptest attack.

## Case E: RT-IoT22, test flow #492, true class ARP_Poisoning

- LLM label: NMAP_TCP_scan; neighbour support 0/3 (ARP_Poisoning x3); c_llm = 0.00 (rejected)
- Final label: ARP_Poisoning (L3, c_knn = 1.00), correct; RAGAS faithfulness 0.167

> The flow features show a high number of SYN flag counts (2.7198) indicating a TCP scan, and the flow duration is relatively long (2.2819), which is typical for network scans.
