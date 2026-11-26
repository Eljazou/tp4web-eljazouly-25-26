package ma.emsi.eljazouly.tp4web.llm;

import dev.langchain4j.data.message.SystemMessage;
import dev.langchain4j.memory.ChatMemory;
import dev.langchain4j.memory.chat.MessageWindowChatMemory;
import dev.langchain4j.model.chat.ChatModel;
import dev.langchain4j.model.google.genai.GoogleGenAiChatModel;
import dev.langchain4j.rag.DefaultRetrievalAugmentor;
import dev.langchain4j.rag.RetrievalAugmentor;
import dev.langchain4j.rag.content.retriever.ContentRetriever;
import dev.langchain4j.rag.content.retriever.WebSearchContentRetriever;
import dev.langchain4j.rag.query.router.LanguageModelQueryRouter;
import dev.langchain4j.rag.query.router.QueryRouter;
import dev.langchain4j.rag.query.transformer.CompressingQueryTransformer;
import dev.langchain4j.rag.query.transformer.QueryTransformer;
import dev.langchain4j.service.AiServices;
import dev.langchain4j.web.search.WebSearchEngine;
import dev.langchain4j.web.search.tavily.TavilyWebSearchEngine;
import jakarta.annotation.PostConstruct;
import jakarta.enterprise.context.Dependent;
import jakarta.inject.Inject;

import java.io.Serializable;
import java.util.HashMap;
import java.util.Map;

/**
 * Classe métier qui gère les échanges avec le LLM (Gemini), grâce à LangChain4j.
 * Le JSON n'apparaît plus nulle part : LangChain4j s'en occupe.
 * TP 4 : l'assistant fait du RAG avec les documents PDF enregistrés par {@link MagasinsEmbeddings}.
 *
 * De portée dependent : elle a la même durée de vie que le backing bean (portée view) dans lequel
 * elle est injectée. Une nouvelle conversation (nouvelle vue) a donc une nouvelle instance,
 * avec une mémoire vide.
 */
@Dependent
public class LlmClient implements Serializable {

    /**
     * Nom du modèle Gemini. gemini-3.5-flash-lite au lieu de gemini-3.5-flash : quota gratuit journalier
     * de gemini-3.5-flash dépassé (erreur 429 RESOURCE_EXHAUSTED) pendant les tests du TP 4.
     */
    private static final String NOM_MODELE = "gemini-3.5-flash-lite";

    /**
     * Rôle système choisi dans la liste déroulante de la page JSF.
     */
    private String systemRole;
    /**
     * L'assistant, dont l'implémentation est générée par AiServices.
     */
    private Assistant assistant;
    /**
     * Mémoire de la conversation (les 10 derniers messages).
     * Comme l'API du LLM est sans état, c'est elle qui permet de renvoyer l'historique à chaque requête.
     */
    private ChatMemory chatMemory;
    // Remarque : l'assistant et la mémoire ne sont pas Serializable. Problème seulement si le
    // serveur doit faire une passivation du backing bean (même remarque qu'au TP 1 pour le client REST).

    /**
     * Les magasins d'embeddings des documents PDF, créés une seule fois pour toute l'application.
     */
    @Inject
    private MagasinsEmbeddings magasinsEmbeddings;

    /**
     * Création du modèle et de l'assistant, après l'injection de magasinsEmbeddings
     * (il n'est pas encore injecté quand le constructeur s'exécute).
     */
    @PostConstruct
    void init() {
        // Récupère la clé secrète pour travailler avec l'API du LLM, mise dans une variable d'environnement
        // du système d'exploitation (comme au TP 1).
        String key = System.getenv("GEMINI_KEY");
        if (key == null || key.isBlank()) {
            throw new IllegalStateException("La variable d'environnement GEMINI_KEY n'est pas définie.");
        }

        // Le modèle de chat (l'énoncé parle de ChatLanguageModel, renommé ChatModel depuis LangChain4j 1.0).
        ChatModel model = GoogleGenAiChatModel.builder()
                .apiKey(key)
                .modelName(NOM_MODELE)
                .temperature(0.7)
                // Logging des requêtes et des réponses (dans le fichier server.log de Payara).
                .logRequestsAndResponses(true)
                .build();

        // Phase 2 du RAG : récupération des segments pertinents dans les documents PDF.
        // Routage : le LM choisit la ou les sources à utiliser pour chaque question, d'après
        // la description en langage naturel du contenu de chaque source.
        // Si aucune source ne convient, aucune n'est utilisée (pas de RAG pour cette question).
        Map<ContentRetriever, String> descriptions = new HashMap<>();
        descriptions.put(magasinsEmbeddings.getContentRetrieverRag(),
                "Support de cours sur l'intelligence artificielle : le fine-tuning et le RAG "
                        + "(Retrieval Augmented Generation) des modèles de langage, les embeddings, "
                        + "les segments, les magasins d'embeddings, le routage des requêtes");
        descriptions.put(magasinsEmbeddings.getContentRetrieverLangchain4j(),
                "Support de cours sur la librairie Java LangChain4j : ChatModel, AiServices, "
                        + "mémoire des conversations, outils (tools), modération, streaming, "
                        + "code Java pour utiliser les LLMs");
        descriptions.put(magasinsEmbeddings.getContentRetrieverCuisine(),
                "Document sur la cuisine marocaine traditionnelle : couscous, tajine, pastilla, "
                        + "harira, thé à la menthe, épices et spécialités régionales");

        // Source supplémentaire : recherche sur le Web avec le moteur de recherche Tavily.
        // Si la clé de Tavily n'est pas définie, l'application fonctionne sans recherche sur le Web.
        String tavilyKey = System.getenv("TAVILY_KEY");
        if (tavilyKey != null && !tavilyKey.isBlank()) {
            WebSearchEngine webSearchEngine = TavilyWebSearchEngine.builder()
                    .apiKey(tavilyKey)
                    .build();
            ContentRetriever contentRetrieverWeb = WebSearchContentRetriever.builder()
                    .webSearchEngine(webSearchEngine)
                    .build();
            descriptions.put(contentRetrieverWeb,
                    "Recherche sur le Web : actualités, événements récents et informations générales "
                            + "qui ne se trouvent dans aucun des documents ci-dessus");
        }
        QueryRouter queryRouter = new LanguageModelQueryRouter(model, descriptions);

        // Transformation de la question, avant le routage et la recherche des segments pertinents.
        // Dans une conversation, une question comme "Et à quoi c'est comparé ?" ne contient pas son sujet ;
        // le LM "compresse" la question et la mémoire de la conversation en une question autonome.
        QueryTransformer queryTransformer = new CompressingQueryTransformer(model);

        RetrievalAugmentor retrievalAugmentor = DefaultRetrievalAugmentor.builder()
                .queryTransformer(queryTransformer)
                .queryRouter(queryRouter)
                .build();

        // Mémoire de 10 messages, puis l'assistant créé par AiServices
        // (chatLanguageModel(...) dans l'énoncé, renommé chatModel(...) depuis LangChain4j 1.0).
        this.chatMemory = MessageWindowChatMemory.withMaxMessages(10);
        this.assistant = AiServices.builder(Assistant.class)
                .chatModel(model)
                .chatMemory(chatMemory)
                .retrievalAugmentor(retrievalAugmentor)
                .build();
    }

    public String getSystemRole() {
        return systemRole;
    }

    /**
     * Fixe le rôle système. La mémoire est d'abord vidée : le rôle système doit être le premier
     * message de la conversation, et un changement de rôle commence une nouvelle conversation.
     *
     * @param systemRole le rôle système.
     */
    public void setSystemRole(String systemRole) {
        this.systemRole = systemRole;
        this.chatMemory.clear();
        this.chatMemory.add(SystemMessage.from(systemRole));
    }

    /**
     * Envoie la question au LLM, par l'intermédiaire de l'assistant.
     *
     * @param question la question de l'utilisateur.
     * @return la réponse du LLM.
     */
    public String envoyerQuestion(String question) {
        return this.assistant.chat(question);
    }
}
