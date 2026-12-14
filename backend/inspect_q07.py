import chromadb

client = chromadb.PersistentClient(
    path="./rag/vectorstore"
)

collection = client.get_collection(
    name="oncoexplain_research"
)

chunk_ids = [
    # Q07: EffNetV2-ViT
    "Hybrid_Deep_Learning_EfficientNetV2_and_Vision_Transformer_EffNetV2-ViT_Model_for_Breast_Cancer_Histopathological_Image_Classification.pdf::p4::c0",
    "Hybrid_Deep_Learning_EfficientNetV2_and_Vision_Transformer_EffNetV2-ViT_Model_for_Breast_Cancer_Histopathological_Image_Classification.pdf::p4::c4",
    "Hybrid_Deep_Learning_EfficientNetV2_and_Vision_Transformer_EffNetV2-ViT_Model_for_Breast_Cancer_Histopathological_Image_Classification.pdf::p11::c0",
    "Hybrid_Deep_Learning_EfficientNetV2_and_Vision_Transformer_EffNetV2-ViT_Model_for_Breast_Cancer_Histopathological_Image_Classification.pdf::p4::c1",

    # Q07: ADBNet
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