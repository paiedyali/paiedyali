# PaieDyali Entreprises — dossier opérationnel RGPD
Version préparatoire 2026-12. Usage interne.
## Cartographie
PaieDyali est responsable des comptes, facturation, support et sécurité ; sous-traitant des bulletins. Render héberge l'application et PostgreSQL en Oregon, accès externe DB fermé. Stripe traite les paiements et OVH la vitrine et les mails ; aucun bulletin ne leur est transmis par l'application. Les PDF sont traités en mémoire, sans historique durable ; purge des références résiduelles et sessions interrompues à tester.
## Conservation cible
- Jetons valables 1 h ; purge des jetons et compteurs expirés après 7 jours.
- Comptes non confirmés : 30 jours, vérifier absence d'engagement financier.
- Comptes résiliés : 90 jours après fin effective, exceptions légales et litiges, conserver preuves contractuelles nécessaires et unicité de promotion.
- Journaux sécurité : 6 mois, sans contenu de paie, secrets ou jetons ; dispositif effectif à valider.
- Factures et pièces comptables : 10 ans, accès limité.
- Sauvegardes des comptes : durée à définir et restauration à tester. Aucun bulletin à inclure.
- Demandes d'effacement : vérifier identité, périmètre et exceptions ; documenter décision. Ne pas supprimer de comptes payants sans rapprochement Stripe.
## Procédure incident
1. Signalement à contact@paiedyali.fr ; consigner heure de connaissance, responsable du suivi, périmètre et symptômes, sans copier de données de paie.
2. Contenir : isoler accès Entreprises si nécessaire, révoquer secrets compromis, préserver preuves.
3. Qualifier confidentialité, intégrité, disponibilité, catégories, personnes et volumes estimés, conséquences et risques ; identifier le rôle de PaieDyali.
4. Sous-traitant : notifier le client responsable sans délai indu et compléter progressivement. Responsable : notifier CNIL sous 72 h après connaissance si risque pour les personnes ; informer les personnes sans délai indu si risque élevé, sous réserve exceptions RGPD.
5. Consigner toutes les violations, même non notifiées, motifs, chronologie, mesures et preuves. Ne pas transmettre de bulletins ou secrets par e-mail.
6. Corriger, tester le rétablissement, clôturer et documenter retour d'expérience.
Direction PaieDyali : responsable opérationnel proposé ; désignation nominative et suppléant à confirmer.
## Transferts
DPA https://render.com/dpa : vérifier couverture contractuelle du compte, annexes, CCT module 3 le cas échéant, sous-traitants, notifications, mesures complémentaires et accès hors EEE. Ne pas déduire une couverture HR de la certification Non-HR. Documenter analyse de transfert, accès administrateurs et nécessité d'AIPD.
## Conditions avant ouverture
- [x] CGV, confidentialité et accord article 28 rédigés et actualisés.
- [x] Conservation cible et procédure incident documentées.
- [ ] DPA applicable et transferts confirmés.
- [ ] Purges, journaux, sauvegardes et restauration validés.
- [ ] Responsable incident désigné, revue juridique et publication des versions définitives.
- [ ] Ne pas ouvrir aux bulletins réels avant validation.
Sources : https://www.cnil.fr/fr/securite-tracer-les-operations ; https://www.cnil.fr/fr/minimiser-les-donnees-collectees ; https://www.cnil.fr/fr/notifier-une-violation-de-donnees-personnelles

## Revue documentaire Render — 7 décembre 2026
- DPA public : https://render.com/dpa ; section 6.2.3, CCT module 3 lorsque PaieDyali est sous-traitant et Render sous-traitant ultérieur ; section 6.2.2, module 2 lorsque PaieDyali est responsable. La section 6.3.9 prévoit la signature réputée des CCT lors de la conclusion du DPA.
- Registre officiel DPF : https://www.dataprivacyframework.gov/participant/9348 ; certification active Non-HR Data. Ne pas considérer automatiquement les bulletins comme couverts ou exclus sans qualification du transfert.
- Documentation sécurité : https://render.com/docs/certifications-compliance ; SOC 2 Type II et ISO 27001 déclarés ; DPA accessible à tous les workspaces via le centre documentaire.
- Décision : conserver Render et l'architecture sans archivage salarial durable. Les traitements en mémoire en Oregon constituent néanmoins un transfert ; les clauses contractuelles et certifications ne suffisent pas seules à conclure à la conformité.
- Reste à obtenir : DPA effectivement applicable au compte PaieDyali, qualification DPF ou CCT pour les données de paie, annexe des mesures techniques, analyse des risques du transfert et des accès administratifs, notifications des sous-traitants, vérification de la purge et de la durée résiduelle en mémoire. Ne pas ouvrir aux bulletins réels avant validation de ces conditions.

## DPA fourni par le titulaire du compte — revue du 7 décembre 2026
Pièce : gdpr-dpa-2025.pdf, 21 pages, version imprimée 2024.12.19. Document générique fourni par le titulaire après demande de téléchargement depuis Render ; conserver le PDF original et la preuve des conditions applicables au compte dans le dossier contractuel privé.
- Préambule : DPA complémentaire aux Terms of Service. Art. 2.1-2.4 : client responsable ou sous-traitant, Render sous-traitant, instructions et suppression/restitution sous réserve légale.
- Art. 6.2.3 : CCT module 3 lorsque le DPF ne s'applique pas et que PaieDyali agit comme sous-traitant. Art. 6.3.9 et annexe B p. 8 : signature réputée à la conclusion de l'accord applicable, sans signature manuscrite distincte systématique. Le PDF générique ne démontre pas à lui seul la date d'acceptation du compte.
- Art. 6.6 : mesures complémentaires et demandes gouvernementales ; analyse concrète du transfert encore nécessaire. Annexe A p. 7 : données sensibles soumises aux restrictions des conditions de service ; vérifier que les bulletins, notamment les mentions relevant de l'article 9, sont autorisés.
- Annexe C pp. 9-10 : AES au repos, TLS 1.2+, audits annuels SOC 2/ISO 27001, accès limités, politique de suppression. Les sauvegardes quotidiennes des systèmes clés ne prouvent pas la sauvegarde de notre PostgreSQL Free ni l'effacement des buffers Streamlit.
- Art. 4.2 : inscription aux notifications https://render.com/trust et délai d'objection de dix jours. Art. 8.6-8.8 : notification sans délai indu, réserve relative aux actes/omissions du client ; primauté des CCT art. 10.
- Statut : revue du DPA et de ses annexes terminée ; preuve d'applicabilité au compte, restrictions des données sensibles, inscription aux notifications, analyse de transfert et tests de purge restent ouverts. Ne pas déclarer la conformité globale ni ouvrir aux bulletins réels sur la seule base du DPA.
