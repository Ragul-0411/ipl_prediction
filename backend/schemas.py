"""
Pydantic Schemas for IPL Prediction & Simulation API endpoints.
"""

from pydantic import BaseModel, Field
from typing import Dict, List, Any, Optional


class LivePredictionRequest(BaseModel):
    batting_team: str = Field(..., json_schema_extra={"example": "Chennai Super Kings"})
    bowling_team: str = Field(..., json_schema_extra={"example": "Mumbai Indians"})
    venue: str = Field(..., json_schema_extra={"example": "Wankhede Stadium, Mumbai"})
    innings: int = Field(1, ge=1, le=2, json_schema_extra={"example": 1})
    overs: float = Field(..., ge=0.1, le=19.5, json_schema_extra={"example": 10.2})
    current_score: int = Field(..., ge=0, le=300, json_schema_extra={"example": 88})
    wickets: int = Field(..., ge=0, le=10, json_schema_extra={"example": 2})
    runs_last_5: int = Field(42, ge=0, le=120, json_schema_extra={"example": 42})
    wickets_last_5: int = Field(1, ge=0, le=5, json_schema_extra={"example": 1})
    target: Optional[int] = Field(0, ge=0, le=350, json_schema_extra={"example": 0})
    pitch_condition: Optional[str] = Field("Normal", json_schema_extra={"example": "Normal"})


class PreMatchPredictionRequest(BaseModel):
    team_1: str = Field(..., json_schema_extra={"example": "Chennai Super Kings"})
    team_2: str = Field(..., json_schema_extra={"example": "Mumbai Indians"})
    venue: str = Field(..., json_schema_extra={"example": "Wankhede Stadium, Mumbai"})
    toss_winner: str = Field(..., json_schema_extra={"example": "Chennai Super Kings"})
    toss_decision: str = Field("Bat", json_schema_extra={"example": "Bat"})
    pitch_condition: Optional[str] = Field("Normal", json_schema_extra={"example": "Normal"})


class PlayerPredictionRequest(BaseModel):
    player_name: str = Field(..., json_schema_extra={"example": "Virat Kohli"})
    opposition_team: str = Field(..., json_schema_extra={"example": "Mumbai Indians"})
    venue: str = Field(..., json_schema_extra={"example": "M Chinnaswamy Stadium, Bengaluru"})
    pitch_condition: Optional[str] = Field("Normal", json_schema_extra={"example": "Normal"})


class HeadToHeadRequest(BaseModel):
    batter_name: str = Field(..., json_schema_extra={"example": "Virat Kohli"})
    bowler_name: str = Field(..., json_schema_extra={"example": "Jasprit Bumrah"})


class SimulationRequest(BaseModel):
    team_1: str = Field(..., json_schema_extra={"example": "Royal Challengers Bengaluru"})
    team_2: str = Field(..., json_schema_extra={"example": "Kolkata Knight Riders"})
    venue: str = Field(..., json_schema_extra={"example": "Eden Gardens, Kolkata"})
    toss_winner: str = Field(..., json_schema_extra={"example": "Kolkata Knight Riders"})
    toss_decision: str = Field("Bowl", json_schema_extra={"example": "Bowl"})
    num_simulations: Optional[int] = Field(1000, ge=100, le=5000, json_schema_extra={"example": 1000})
