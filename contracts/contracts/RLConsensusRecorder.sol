// SPDX-License-Identifier: MIT
pragma solidity ^0.4.25;

contract RLConsensusRecorder {
    event RoundRecorded(
        bytes32 indexed payloadHash,
        uint256 indexed roundId,
        string channel,
        uint256 selectedM,
        uint256 selectedN,
        uint256 usedN,
        address recorder
    );

    event RoundRecordedV2(
        bytes32 indexed payloadHash,
        uint256 indexed roundId,
        string channel,
        uint256 selectedM,
        uint256 selectedN,
        uint256 usedN,
        bytes32 txRoot,
        bytes32 committeeRoot,
        bytes32 certificateHash,
        uint256 candidateNodeCount,
        address recorder
    );

    event AgentEvidenceRecorded(
        uint256 indexed roundId,
        bytes32 prepareRoot,
        bytes32 commitRoot,
        bytes32 candidateBlockHash,
        bytes32 vrfRoot,
        uint256 prepareVotes,
        uint256 commitVotes,
        uint256 vrfValidCount,
        address recorder
    );

    struct RoundRecord {
        bytes32 payloadHash;
        string channel;
        uint256 selectedM;
        uint256 selectedN;
        uint256 usedN;
        address recorder;
        uint256 blockNumber;
    }

    struct RoundEvidence {
        bytes32 txRoot;
        bytes32 committeeRoot;
        bytes32 certificateHash;
        uint256 candidateNodeCount;
        address recorder;
        uint256 blockNumber;
    }

    struct RoundAgentEvidence {
        bytes32 prepareRoot;
        bytes32 commitRoot;
        bytes32 candidateBlockHash;
        bytes32 vrfRoot;
        uint256 prepareVotes;
        uint256 commitVotes;
        uint256 vrfValidCount;
        address recorder;
        uint256 blockNumber;
    }

    mapping(uint256 => RoundRecord) public records;
    mapping(uint256 => RoundEvidence) public evidences;
    mapping(uint256 => RoundAgentEvidence) public agentEvidences;

    function _storeRound(
        bytes32 payloadHash,
        uint256 roundId,
        string channel,
        uint256 selectedM,
        uint256 selectedN,
        uint256 usedN
    ) internal {
        records[roundId] = RoundRecord(
            payloadHash,
            channel,
            selectedM,
            selectedN,
            usedN,
            msg.sender,
            block.number
        );
    }

    function _storeEvidence(
        uint256 roundId,
        bytes32 txRoot,
        bytes32 committeeRoot,
        bytes32 certificateHash,
        uint256 candidateNodeCount
    ) internal {
        evidences[roundId] = RoundEvidence(
            txRoot,
            committeeRoot,
            certificateHash,
            candidateNodeCount,
            msg.sender,
            block.number
        );
    }

    function recordRound(
        bytes32 payloadHash,
        uint256 roundId,
        string channel,
        uint256 selectedM,
        uint256 selectedN,
        uint256 usedN
    ) public {
        _storeRound(
            payloadHash,
            roundId,
            channel,
            selectedM,
            selectedN,
            usedN
        );
        emit RoundRecorded(payloadHash, roundId, channel, selectedM, selectedN, usedN, msg.sender);
    }

    function recordRoundV2(
        bytes32 payloadHash,
        uint256 roundId,
        string channel,
        uint256 selectedM,
        uint256 selectedN,
        uint256 usedN,
        bytes32 txRoot,
        bytes32 committeeRoot,
        bytes32 certificateHash,
        uint256 candidateNodeCount
    ) public {
        _storeRound(
            payloadHash,
            roundId,
            channel,
            selectedM,
            selectedN,
            usedN
        );
        _storeEvidence(
            roundId,
            txRoot,
            committeeRoot,
            certificateHash,
            candidateNodeCount
        );
        emit RoundRecorded(payloadHash, roundId, channel, selectedM, selectedN, usedN, msg.sender);
        emit RoundRecordedV2(
            payloadHash,
            roundId,
            channel,
            selectedM,
            selectedN,
            usedN,
            txRoot,
            committeeRoot,
            certificateHash,
            candidateNodeCount,
            msg.sender
        );
    }

    function recordAgentEvidence(
        uint256 roundId,
        bytes32 prepareRoot,
        bytes32 commitRoot,
        bytes32 candidateBlockHash,
        bytes32 vrfRoot,
        uint256 prepareVotes,
        uint256 commitVotes,
        uint256 vrfValidCount
    ) public {
        RoundAgentEvidence storage evidence = agentEvidences[roundId];
        evidence.prepareRoot = prepareRoot;
        evidence.commitRoot = commitRoot;
        evidence.candidateBlockHash = candidateBlockHash;
        evidence.vrfRoot = vrfRoot;
        evidence.prepareVotes = prepareVotes;
        evidence.commitVotes = commitVotes;
        evidence.vrfValidCount = vrfValidCount;
        evidence.recorder = msg.sender;
        evidence.blockNumber = block.number;
        emit AgentEvidenceRecorded(
            roundId,
            prepareRoot,
            commitRoot,
            candidateBlockHash,
            vrfRoot,
            prepareVotes,
            commitVotes,
            vrfValidCount,
            msg.sender
        );
    }
}

