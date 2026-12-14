import chromadb

client = chromadb.PersistentClient(
    path="./rag/vectorstore"
)

collection = client.get_collection(
    name="oncoexplain_research"
)

chunk_ids = [
    # Q03
    "ADBNet_An_Attention-Guided_Deep_Broad_Convolutional_Neural_Network_for_the_Classification_of_Breast_Cancer_Histopathology_Images.pdf::p5::c0",
    "ADBNet_An_Attention-Guided_Deep_Broad_Convolutional_Neural_Network_for_the_Classification_of_Breast_Cancer_Histopathology_Images.pdf::p5::c1",

    # Q04
    "ADBNet_An_Attention-Guided_Deep_Broad_Convolutional_Neural_Network_for_the_Classification_of_Breast_Cancer_Histopathology_Images.pdf::p6::c0",

    # Q07
    "ADBNet_An_Attention-Guided_Deep_Broad_Convolutional_Neural_Network_for_the_Classification_of_Breast_Cancer_Histopathology_Images.pdf::p4::c0",
]

results = collection.get(
    ids=chunk_ids,
    include=["documents", "metadatas"]
)

for i, chunk_id in enumerate(results["ids"]):
    print("\n" + "=" * 80)
    print("CHUNK:", chunk_id)
    print("METADATA:", results["metadatas"][i])
    print("TEXT:")
    print(results["documents"][i])