package ma.emsi.eljazouly.tp4web.llm;

import dev.langchain4j.data.document.Document;
import dev.langchain4j.data.document.DocumentParser;
import dev.langchain4j.data.document.loader.ClassPathDocumentLoader;
import dev.langchain4j.data.document.parser.apache.tika.ApacheTikaDocumentParser;
import dev.langchain4j.data.document.splitter.DocumentSplitters;
import dev.langchain4j.data.embedding.Embedding;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.model.embedding.onnx.allminilml6v2.AllMiniLmL6V2EmbeddingModel;
import dev.langchain4j.rag.content.retriever.ContentRetriever;
import dev.langchain4j.rag.content.retriever.EmbeddingStoreContentRetriever;
import dev.langchain4j.store.embedding.EmbeddingStore;
import dev.langchain4j.store.embedding.inmemory.InMemoryEmbeddingStore;
import jakarta.annotation.PostConstruct;
import jakarta.enterprise.context.ApplicationScoped;
import jakarta.enterprise.context.Initialized;
import jakarta.enterprise.event.Observes;

import java.util.List;
import java.util.logging.Level;
import java.util.logging.Logger;

/**
 * Phase 1 du RAG (ingestion), faite une seule fois pour toute l'application.
 * Les fichiers PDF (dans src/main/resources) sont analysés, découpés en segments, et les embeddings
 * des segments sont enregistrés dans des magasins d'embeddings en mémoire : un magasin par document.
 * <p>
 * De portée application : les embeddings ne sont pas recalculés à chaque conversation ou à chaque requête.
 * Tous les LlmClient (un par conversation) utilisent les mêmes ContentRetrievers.
 */
@ApplicationScoped
public class MagasinsEmbeddings {

    private static final Logger LOGGER = Logger.getLogger(MagasinsEmbeddings.class.getName());

    /**
     * Logger de LangChain4j. Les requêtes et les réponses du LLM sont loggées au niveau FINE
     * (DEBUG pour SLF4J) ; il faut ce niveau pour les voir dans le fichier server.log de Payara.
     * Référence gardée dans une variable static pour que la configuration ne soit pas perdue.
     */
    private static final Logger LOGGER_LANGCHAIN4J = Logger.getLogger("dev.langchain4j");

    /**
     * Modèle d'embeddings exécuté localement (pas besoin de clé).
     * Il sert à l'ingestion et aussi à calculer l'embedding des questions pendant la phase 2.
     */
    private EmbeddingModel embeddingModel;

    /**
     * ContentRetriever pour le support de cours sur le RAG.
     */
    private ContentRetriever contentRetrieverRag;
    /**
     * ContentRetriever pour le support de cours sur LangChain4j (déjà utilisé au TP 2).
     */
    private ContentRetriever contentRetrieverLangchain4j;
    /**
     * ContentRetriever pour le document sur la cuisine marocaine (thème sans rapport avec l'IA).
     */
    private ContentRetriever contentRetrieverCuisine;

    /**
     * Ingestion des documents, à la création du bean.
     */
    @PostConstruct
    void init() {
        LOGGER_LANGCHAIN4J.setLevel(Level.FINE);
        long debut = System.currentTimeMillis();
        embeddingModel = new AllMiniLmL6V2EmbeddingModel();
        contentRetrieverRag = creerContentRetriever(creerEmbeddingStore("rag.pdf"));
        contentRetrieverLangchain4j = creerContentRetriever(creerEmbeddingStore("langchain4j.pdf"));
        contentRetrieverCuisine = creerContentRetriever(creerEmbeddingStore("cuisine-marocaine.pdf"));
        LOGGER.info("Ingestion des documents pour le RAG terminée en "
                + (System.currentTimeMillis() - debut) + " ms");
    }

    /**
     * Pour faire l'ingestion au démarrage de l'application, plutôt qu'à la première question
     * (un bean de portée application n'est créé que lorsqu'on l'utilise pour la première fois).
     */
    void auDemarrage(@Observes @Initialized(ApplicationScoped.class) Object event) {
        // Appel d'une méthode pour forcer la création du bean (le bean injecté est un proxy).
        getContentRetrieverRag();
    }

    /**
     * Phase 1 du RAG pour un fichier PDF de src/main/resources : parsing, découpage en segments,
     * calcul des embeddings et enregistrement dans un magasin d'embeddings en mémoire.
     */
    private EmbeddingStore<TextSegment> creerEmbeddingStore(String nomFichier) {
        DocumentParser documentParser = new ApacheTikaDocumentParser();
        // Le chargeur de classes de l'application Web trouve les fichiers de WEB-INF/classes.
        Document document = ClassPathDocumentLoader.loadDocument(nomFichier, documentParser,
                Thread.currentThread().getContextClassLoader());
        List<TextSegment> segments = DocumentSplitters.recursive(600, 60).split(document);
        List<Embedding> embeddings = embeddingModel.embedAll(segments).content();
        EmbeddingStore<TextSegment> embeddingStore = new InMemoryEmbeddingStore<>();
        embeddingStore.addAll(embeddings, segments);
        LOGGER.info(nomFichier + " : " + segments.size() + " segments enregistrés");
        return embeddingStore;
    }

    private ContentRetriever creerContentRetriever(EmbeddingStore<TextSegment> embeddingStore) {
        return EmbeddingStoreContentRetriever.builder()
                .embeddingStore(embeddingStore)
                .embeddingModel(embeddingModel)
                .maxResults(2)
                .minScore(0.5)
                .build();
    }

    public ContentRetriever getContentRetrieverRag() {
        return contentRetrieverRag;
    }

    public ContentRetriever getContentRetrieverLangchain4j() {
        return contentRetrieverLangchain4j;
    }

    public ContentRetriever getContentRetrieverCuisine() {
        return contentRetrieverCuisine;
    }
}
